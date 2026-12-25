"""Bu testler internete bağlanmaz; wiki sayfası küçük örneklerle taklit edilir."""
import html
import io

import pandas as pd
import pytest

import similar_champions as sc
import update_data as ud


def wiki_page(lua):
    return ('<pre>belge örneği</pre><div class="mw-script mw-highlight" dir="ltr">'
            f'<pre><span class="line">{html.escape(lua)}</span></pre></div>')


def serve(monkeypatch, page):
    monkeypatch.setattr(ud.urllib.request, 'urlopen', lambda *args, **kwargs: io.BytesIO(page.encode('utf-8')))


# --- Lua okuma ---

def test_parses_nested_tables_lists_and_comments():
    lua = '''-- <pre>
    return {
      ["Kai'Sa"] = {["id"] = 145, role = {"Marksman", 'Assassin'}, ["stats"] = {["as_lvl"] = 1.8}}, -- not
      ["Say \\"hi\\""] = {["a"] = {[1] = "x", [2] = "y"}, ["b"] = true, ["c"] = nil, ["d"] = {}},
    }'''
    assert ud.parse_lua_table(lua) == {
        "Kai'Sa": {'id': 145, 'role': ['Marksman', 'Assassin'], 'stats': {'as_lvl': 1.8}},
        'Say "hi"': {'a': {1: 'x', 2: 'y'}, 'b': True, 'c': None, 'd': []},
    }


@pytest.mark.parametrize('expression, expected', [
    ('-5', -5), ('.5', 0.5), ('1e3', 1000), ('410+1000/17', 410 + 1000 / 17), ('10-2-3', 5), ('2*(3+4)', 14),
])
def test_parses_numbers_and_arithmetic(expression, expected):
    assert ud.parse_lua_table(f'return {{["x"] = {expression}}}') == {'x': pytest.approx(expected)}


@pytest.mark.parametrize('lua', [
    'return {["x"] = os.execute("calc")}', 'return {["x"] = print}', 'return {["x"] = 1', 'return {} print()',
    'return {["x"] = 1 ["y"] = 2}',
])
def test_anything_other_than_data_is_rejected(lua):
    with pytest.raises(ValueError):
        ud.parse_lua_table(lua)


def test_source_is_taken_from_the_code_block_not_the_documentation():
    lua = 'return {["Kha\'Zix"] = {["a"] = "<b> & c"}}'
    assert ud.extract_source(wiki_page(lua)) == lua


def test_page_without_source_is_reported():
    with pytest.raises(ValueError, match='Lua kaynağı bulunamadı'):
        ud.extract_source('<html><pre>başka bir şey</pre></html>')


# --- Dosyaya yazma ---

def test_output_can_be_read_back_by_the_model(tmp_path):
    current = pd.read_csv(sc.DATA_PATH, index_col=0)
    champion = {'id': 240.1, 'apiname': 'Kled', 'herotype': 'Fighter', 'resource': 'None', 'rangetype': 'Melee',
                'adaptivetype': 'Physical', 'role': ['Skirmisher', 'Diver'], 'client_positions': ['Top'],
                'stats': {'hp_base': 410 + 1000 / 17}}
    data = ud.to_dataframe({'Kled & Skaarl': champion})
    assert list(data.columns) == list(current.columns)

    data.to_csv(tmp_path / 'data.csv')
    row = sc.load_data(tmp_path / 'data.csv').iloc[0]
    assert (row['name'], row['champion_id'], row['resource']) == ('Kled & Skaarl', 240, 'None')
    assert (row['role'], row['client_positions']) == (['Diver', 'Skirmisher'], ['Top'])
    assert row['stats'] == champion['stats']


@pytest.mark.parametrize('page', [
    '<html>bakımdayız</html>',
    wiki_page('return {["Zed"] = {["id"] = 238, ["apiname"] = "Zed"}}'),
])
def test_failed_update_keeps_the_existing_file(monkeypatch, tmp_path, page):
    output = tmp_path / 'lolchamp.csv'
    output.write_text('eski veri', encoding='utf-8')
    serve(monkeypatch, page)
    with pytest.raises((ValueError, TypeError, KeyError)):
        ud.main(['-o', str(output)])
    assert output.read_text(encoding='utf-8') == 'eski veri'


def test_too_few_champions_is_rejected(tmp_path):
    pd.read_csv(sc.DATA_PATH, index_col=0, keep_default_na=False).head(50).to_csv(tmp_path / 'data.csv')
    with pytest.raises(ValueError, match='eksik olabilir'):
        ud.check(tmp_path / 'data.csv')
