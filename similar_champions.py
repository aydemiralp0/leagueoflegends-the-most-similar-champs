"""Bir League of Legends şampiyonuna en çok benzeyen şampiyonları bulur.

Komut satırından:  python similar_champions.py "Lee Sin" -n 5
"""
import argparse
import ast
import difflib
import os
from pathlib import Path

# Veri küçük, tek çekirdek yeterli. Bu ayar olmadan joblib bazı Windows sürümlerinde
# çekirdek sayısını okuyamayıp ekrana hata dökümü yazıyor.
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

DATA_PATH = Path(__file__).with_name('lolchamp.csv')
METRIC = 'manhattan'

STAT_COLS = ['hp_base', 'hp_lvl', 'mp_base', 'mp_lvl', 'arm_base', 'arm_lvl', 'mr_base', 'mr_lvl',
             'hp5_base', 'hp5_lvl', 'mp5_base', 'mp5_lvl', 'dam_base', 'dam_lvl', 'as_base', 'as_lvl',
             'range', 'ms', 'acquisition_radius', 'selection_radius', 'pathing_radius']
PLAYSTYLE_COLS = ['difficulty', 'damage', 'toughness', 'control', 'mobility', 'utility', 'style']
KEPT_COLS = ['name', 'champion_id', 'apiname', 'herotype', 'alttype', 'role', 'client_positions',
             'rangetype', 'adaptivetype', 'resource', *PLAYSTYLE_COLS, 'stats']

# Sırasız kategoriler: StandardScaler'a girmeyen one-hot kolonların önekleri
ONEHOT_PREFIXES = ('herotype_', 'resource_', 'role_')

GROUP_WEIGHTS = {
    'stats': 1.0,
    'playstyle': 2.0,   # şampiyonun oynanışını tanımlayan skorlar
    'position': 1.5,    # pozisyon bilgisi de önemli ama biraz daha az
    'herotype': 2.0,    # sınıf bilgisi: bu ikisi tasarım kararı, nedeni notebook'un ağırlık bölümünde
    'role': 2.0,
}


# --- Veri hazırlama ---

def load_data(path=DATA_PATH):
    """CSV'yi okuyup temizler. Bozuk bir satır sessizce atlanmaz, hata verir."""
    df = pd.read_csv(path).rename(columns={'Unnamed: 0': 'name'})  # ilk kolon oyundaki ad

    # Bazı şampiyonların formları ayrı satırda (Kled 240.0 / Kled & Skaarl 240.1).
    # id'nin tam kısmı şampiyonu belirtir.
    df['champion_id'] = df['id'].astype(int)

    # Aynı apiname'i taşıyan formlara görünen adından benzersiz isim ver (Kled & Skaarl -> KledSkaarl)
    dup = df['apiname'].duplicated()
    df.loc[dup, 'apiname'] = df.loc[dup, 'name'].str.replace(r'[^A-Za-z]', '', regex=True)

    # CSV'deki "None" metni "kaynak kullanmıyor" demek; pandas bunu eksik veri sayıyor
    df['resource'] = df['resource'].fillna('None')

    # literal_eval yalnızca veri okur, kod çalıştırmaz
    df['stats'] = df['stats'].apply(ast.literal_eval)
    for col in ['client_positions', 'role']:
        df[col] = df[col].apply(lambda text: sorted(ast.literal_eval(text)))

    return df[KEPT_COLS]


def _multi_hot(values, prefix):
    mlb = MultiLabelBinarizer()
    encoded = mlb.fit_transform(values)
    return pd.DataFrame(encoded, columns=[f'{prefix}_{c}' for c in mlb.classes_], index=values.index)


def build_features(df):
    """Her şampiyon için ölçeklenmemiş özellik tablosunu oluşturur."""
    stats = pd.DataFrame(df['stats'].tolist(), index=df.index)[STAT_COLS]

    # Eksik değerleri aynı menzil tipindeki (Melee/Ranged) şampiyonların medyanıyla doldur
    median = stats['acquisition_radius'].groupby(df['rangetype']).transform('median')
    stats['acquisition_radius'] = stats['acquisition_radius'].fillna(median)

    return pd.concat([
        stats,
        df[PLAYSTYLE_COLS],
        pd.get_dummies(df['herotype'], prefix='herotype'),
        pd.get_dummies(df['resource'], prefix='resource'),
        _multi_hot(df['role'], 'role'),
        pd.get_dummies(df['rangetype'], prefix='rangetype', drop_first=True),
        _multi_hot(df['client_positions'], 'client_pos'),
        pd.get_dummies(df['adaptivetype'], prefix='adaptivetype', drop_first=True),
    ], axis=1).astype(float)


def scale_features(features):
    """Sayısal özellikleri standartlaştırır, sırasız kategorileri 0.5 ile çarpar.

    One-hot kolonlar StandardScaler'a girseydi tek şampiyonlu kaynaklar (ör. Blood Well) çok büyük
    değerler alır, o şampiyon herkesten yapay olarak uzaklaşırdı. 0.5 ile çarpınca iki farklı
    kategori arasındaki manhattan uzaklığı tam 1 olur.
    """
    onehot = [c for c in features.columns if c.startswith(ONEHOT_PREFIXES)]
    other = [c for c in features.columns if c not in onehot]
    scaled = features.copy()
    scaled[other] = StandardScaler().fit_transform(features[other])
    scaled[onehot] *= 0.5
    return scaled


# --- Model ---

def feature_group(name):
    """Bir özellik kolonunun hangi ağırlık grubuna girdiğini söyler."""
    if name in PLAYSTYLE_COLS:
        return 'playstyle'
    for prefix, group in [('client_pos_', 'position'), ('herotype_', 'herotype'), ('role_', 'role')]:
        if name.startswith(prefix):
            return group
    return 'stats'


def weight_features(scaled, group_weights=GROUP_WEIGHTS):
    """Ölçeklenmiş özellikleri grup ağırlıklarıyla çarpıp numpy dizisi döndürür."""
    weights = np.array([group_weights[feature_group(name)] for name in scaled.columns])
    return scaled.to_numpy() * weights


def build_model(path=DATA_PATH):
    """Veriyi hazırlar ve (df, ağırlıklı özellikler, KNN modeli) döndürür."""
    df = load_data(path)
    feats = weight_features(scale_features(build_features(df)))
    return df, feats, NearestNeighbors(metric=METRIC).fit(feats)


# --- Öneri ---

def normalize_name(name):
    """Büyük/küçük harf, boşluk ve noktalama farkını yok sayar: "Kha'Zix" -> "khazix"."""
    return ''.join(ch for ch in name.casefold().replace('ı', 'i') if ch.isalnum())


def find_champion(champion_name, df):
    """Oyundaki adı veya apiname'i verilen şampiyonun satır indeksini döndürür."""
    lookup = {}
    for col in ['apiname', 'name']:
        for idx, value in df[col].items():
            lookup[normalize_name(value)] = idx
    key = normalize_name(champion_name)
    if key not in lookup:
        close = difflib.get_close_matches(key, lookup, n=3)
        names = list(dict.fromkeys(df.loc[lookup[c], 'name'] for c in close))
        hint = f" Şunu mu demek istediniz: {', '.join(names)}?" if names else ''
        raise ValueError(f"'{champion_name}' isimli şampiyon bulunamadı.{hint}")
    return lookup[key]


def find_similar_champions(champion_name, df, feats, knn_model, n=5):
    """Verilen şampiyon için en benzer n şampiyonu bulur (n fazlaysa hepsini döndürür).

    n=5 bir ölçüm sonucu değil, okunması kolay bir liste uzunluğu.
    """
    if n < 1:
        raise ValueError('n en az 1 olmalı.')
    idx = find_champion(champion_name, df)
    # Tüm şampiyonları uzaklığa göre sırala, sonra kendisini ve kendi formlarını ele
    distances, indices = knn_model.kneighbors([feats[idx]], n_neighbors=len(df))
    similar = df.iloc[indices[0]][['champion_id', 'name', 'herotype', 'role']].copy()
    similar['role'] = similar['role'].str.join(', ')
    similar['distance'] = distances[0]
    similar = similar[similar['champion_id'] != df.loc[idx, 'champion_id']]
    # Başka bir şampiyonun iki formu birden listede yer kaplamasın
    similar = similar.drop_duplicates('champion_id').head(n)
    return similar.drop(columns='champion_id').reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Bir şampiyona en çok benzeyen şampiyonları listeler.')
    parser.add_argument('champion', help='şampiyon adı, ör. "Lee Sin"')
    parser.add_argument('-n', type=int, default=5, help='kaç şampiyon listelensin (varsayılan: 5)')
    args = parser.parse_args(argv)
    try:
        result = find_similar_champions(args.champion, *build_model(), n=args.n)
    except ValueError as e:
        parser.error(str(e))
    print(result.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
