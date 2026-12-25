"""lolchamp.csv dosyasını League of Legends Wiki'deki güncel şampiyon verisiyle yeniler.

Kullanım:  python update_data.py

Veri CC BY-SA 3.0 lisanslıdır. Wiki'nin robots.txt dosyası ?action= ve api.php adreslerini otomatik
araçlara kapattığı için veri, herkese açık normal sayfadan okunur.
"""
import argparse
import html
import re
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

import similar_champions as sc

SOURCE_URL = 'https://wiki.leagueoflegends.com/en-us/Module:ChampionData/data'
USER_AGENT = 'similar-champions-updater/1.0'
MIN_CHAMPIONS = 170  # bundan az şampiyon gelirse sayfa eksik okunmuş demektir

COLUMNS = ['id', 'apiname', 'title', 'difficulty', 'herotype', 'alttype', 'resource', 'stats', 'rangetype',
           'date', 'patch', 'changes', 'role', 'client_positions', 'external_positions', 'damage', 'toughness',
           'control', 'mobility', 'utility', 'style', 'adaptivetype', 'be', 'rp', 'skill_i', 'skill_q',
           'skill_w', 'skill_e', 'skill_r', 'skills', 'fullname', 'nickname']
SET_COLUMNS = ['role', 'client_positions', 'external_positions']

LUA_TOKEN = re.compile(r'''
    (?P<skip>\s+|--[^\n]*)
  | (?P<string>"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')
  | (?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<symbol>[{}\[\]()=,;+\-*/])
''', re.VERBOSE)
LUA_CONSTANTS = {'true': True, 'false': False, 'nil': None}


def parse_lua_table(text):
    """'return { ... }' biçimindeki bir Lua veri tablosunu okur. Yalnızca veri okur, kod çalıştırmaz."""
    tokens, pos = [], 0
    while pos < len(text):
        match = LUA_TOKEN.match(text, pos)
        if not match:
            raise ValueError(f'Beklenmeyen Lua ifadesi: {text[pos:pos + 40]!r}')
        if match.lastgroup != 'skip':
            tokens.append((match.lastgroup, match.group()))
        pos = match.end()
    tokens.append(('end', ''))
    i = 0

    def take(expected=None):
        nonlocal i
        kind, value = tokens[i]
        if expected is not None and value != expected:
            raise ValueError(f'{expected!r} beklenirken {value!r} bulundu')
        i += 1
        return kind, value

    def parse_value():
        """Bir değer okur; 410+1000/17 gibi hesaplar da veri sayılır."""
        result = parse_product()
        while tokens[i] in (('symbol', '+'), ('symbol', '-')):
            result = result + parse_product() if take()[1] == '+' else result - parse_product()
        return result

    def parse_product():
        result = parse_single()
        while tokens[i] in (('symbol', '*'), ('symbol', '/')):
            result = result * parse_single() if take()[1] == '*' else result / parse_single()
        return result

    def parse_single():
        if tokens[i] == ('symbol', '{'):
            return parse_table()
        kind, value = take()
        if (kind, value) == ('symbol', '-'):
            return -parse_single()
        if (kind, value) == ('symbol', '('):
            result = parse_value()
            take(')')
            return result
        if kind == 'string':
            return re.sub(r'\\(.)', r'\1', value[1:-1])
        if kind == 'number':
            return float(value) if re.search(r'[.eE]', value) else int(value)
        if kind == 'name' and value in LUA_CONSTANTS:
            return LUA_CONSTANTS[value]
        raise ValueError(f'Değer beklenirken {value!r} bulundu')

    def parse_table():
        """Anahtarlı tabloyu sözlük, anahtarsız tabloyu liste olarak döndürür."""
        take('{')
        items, keyed = [], {}
        while tokens[i] != ('symbol', '}'):
            if tokens[i] == ('symbol', '['):
                take('[')
                key = parse_value()
                take(']')
                take('=')
                keyed[key] = parse_value()
            elif tokens[i][0] == 'name' and tokens[i + 1] == ('symbol', '='):
                key = take()[1]
                take('=')
                keyed[key] = parse_value()
            else:
                items.append(parse_value())
            if tokens[i] != ('symbol', '}'):
                if tokens[i][1] not in (',', ';'):
                    raise ValueError(f"',' beklenirken {tokens[i][1]!r} bulundu")
                take()
        take('}')
        if items and keyed:
            return {**dict(enumerate(items, start=1)), **keyed}
        return keyed if keyed else items

    take('return')
    table = parse_table()
    if tokens[i][0] != 'end':
        raise ValueError(f'Tablodan sonra beklenmeyen ifade: {tokens[i][1]!r}')
    return table


def extract_source(page):
    """Wiki sayfasının HTML'inden modülün Lua kaynağını çıkarır."""
    match = re.search(r'<div class="[^"]*mw-script[^"]*"[^>]*>\s*<pre[^>]*>(.*?)</pre>', page, re.DOTALL)
    if not match:
        raise ValueError('Sayfada Lua kaynağı bulunamadı; wiki sayfasının yapısı değişmiş olabilir.')
    return html.unescape(re.sub(r'<[^>]+>', '', match.group(1)))


def to_dataframe(champions):
    """Ayrıştırılmış veriyi lolchamp.csv ile aynı biçime getirir."""
    rows = {}
    for name, data in champions.items():
        row = {col: data.get(col) for col in COLUMNS}
        for col in SET_COLUMNS:
            values = ', '.join(repr(v) for v in sorted(set(row[col] or [])))
            row[col] = f'{{{values}}}' if values else 'set()'
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient='index', columns=COLUMNS)


def check(path):
    """Yeni dosyanın modelde kullanılabildiğini doğrular; sorun varsa ValueError verir."""
    df = sc.load_data(path)
    if df['champion_id'].nunique() < MIN_CHAMPIONS:
        raise ValueError(f"Yalnızca {df['champion_id'].nunique()} şampiyon bulundu, veri eksik olabilir.")
    features = sc.build_features(df)
    missing = features.columns[features.isna().any()].tolist()
    if missing:
        raise ValueError(f'Eksik değer içeren özellikler: {missing}')
    return df


def main(argv=None):
    parser = argparse.ArgumentParser(description="Şampiyon verisini League of Legends Wiki'den yeniler.")
    parser.add_argument('-o', '--output', type=Path, default=sc.DATA_PATH, help='yazılacak CSV dosyası')
    args = parser.parse_args(argv)

    request = urllib.request.Request(SOURCE_URL, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        page = response.read().decode('utf-8')
    data = to_dataframe(parse_lua_table(extract_source(page)))

    # Önce geçici dosyada doğrula; sorun çıkarsa mevcut veri olduğu gibi kalır
    with tempfile.TemporaryDirectory() as folder:
        candidate = Path(folder) / 'lolchamp.csv'
        data.to_csv(candidate, lineterminator='\n')
        df = check(candidate)
        args.output.write_bytes(candidate.read_bytes())
    print(f"{args.output}: {df['champion_id'].nunique()} champions, {len(df)} rows")


if __name__ == '__main__':
    main()
