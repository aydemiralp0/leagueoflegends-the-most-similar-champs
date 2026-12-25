import numpy as np
import pandas as pd
import pytest

import similar_champions as sc


@pytest.fixture(scope='module')
def model():
    return sc.build_model()


@pytest.fixture(scope='module')
def df(model):
    return model[0]


@pytest.fixture(scope='module')
def features(df):
    return sc.build_features(df)


def row(df, name):
    return df.loc[sc.find_champion(name, df)]


# --- Veri hazırlama ---

def test_names_are_unique(df):
    assert df['name'].is_unique
    assert df['apiname'].is_unique


def test_forms_share_a_champion_id(df):
    assert row(df, 'Kled')['champion_id'] == row(df, 'Kled & Skaarl')['champion_id']
    assert row(df, 'Gnar')['champion_id'] == row(df, 'Mega Gnar')['champion_id']


def test_champions_without_a_resource_are_labelled_none(df):
    assert row(df, 'Garen')['resource'] == 'None'
    assert row(df, 'Ahri')['resource'] == 'Mana'
    assert 'Unknown' not in df['resource'].values


def test_features_have_no_missing_values(features):
    assert not features.isna().any().any()


def test_missing_acquisition_radius_uses_range_type_median(df, features):
    raw = df['stats'].apply(lambda s: s.get('acquisition_radius', np.nan))
    assert raw.isna().any()
    for range_type in ['Melee', 'Ranged']:
        same_type = df['rangetype'] == range_type
        filled = features.loc[same_type & raw.isna(), 'acquisition_radius']
        assert (filled == raw[same_type].median()).all()


@pytest.mark.parametrize('column', ['herotype', 'resource'])
def test_all_categories_are_equally_far_apart(df, features, column):
    scaled = sc.scale_features(features)
    points = scaled[[c for c in scaled.columns if c.startswith(f'{column}_')]].to_numpy()
    distance = np.abs(points[:, None] - points[None]).sum(axis=2)
    same = df[column].to_numpy()[:, None] == df[column].to_numpy()[None]
    assert (distance[same] == 0).all()
    assert (distance[~same] == 1).all()


def test_csv_text_is_never_executed(tmp_path):
    marker = tmp_path / 'executed'
    raw = pd.read_csv(sc.DATA_PATH, index_col=0)
    raw.iloc[0, raw.columns.get_loc('client_positions')] = f'open({str(marker)!r}, "w")'
    raw.to_csv(tmp_path / 'data.csv', index_label='')
    with pytest.raises(ValueError):
        sc.load_data(tmp_path / 'data.csv')
    assert not marker.exists()


# --- Ağırlıklar ---

def test_group_weights_are_applied_to_the_right_columns(features):
    scaled = sc.scale_features(features)
    weighted = pd.DataFrame(sc.weight_features(scaled), columns=scaled.columns)
    for column, weight in {'hp_base': 1.0, 'damage': 2.0, 'client_pos_Top': 1.5,
                           'herotype_Mage': 2.0, 'role_Burst': 2.0, 'resource_Mana': 1.0}.items():
        np.testing.assert_allclose(weighted[column], scaled[column] * weight)


# --- Arama ---

@pytest.mark.parametrize('query, expected', [
    ('Wukong', 'MonkeyKing'), ('MonkeyKing', 'MonkeyKing'), ('Lee Sin', 'LeeSin'), ('zed', 'Zed'),
    ("Kha'Zix", 'Khazix'), ('dr mundo', 'DrMundo'), ('İrelia', 'Irelia'), ('ırelia', 'Irelia'),
])
def test_find_champion_accepts_common_spellings(df, query, expected):
    assert row(df, query)['apiname'] == expected


def test_every_champion_is_found_by_both_names(df):
    for column in ['name', 'apiname']:
        for idx, value in df[column].items():
            assert sc.find_champion(value, df) == idx


def test_unknown_name_suggests_close_matches(df):
    with pytest.raises(ValueError, match='Dr. Mundo'):
        sc.find_champion('Mundo', df)


# --- Öneriler ---

def test_no_champion_recommends_itself_or_its_own_form(model, df):
    ids = df.set_index('name')['champion_id']
    for name in df['name']:
        result = sc.find_similar_champions(name, *model)
        assert len(result) == 5
        assert ids[name] not in ids[result['name']].values
        assert ids[result['name']].is_unique


def test_results_are_sorted_by_distance(model):
    assert sc.find_similar_champions('Zed', *model, n=20)['distance'].is_monotonic_increasing


def test_n_larger_than_the_data_returns_every_other_champion(model, df):
    assert len(sc.find_similar_champions('Zed', *model, n=1000)) == df['champion_id'].nunique() - 1


@pytest.mark.parametrize('n', [0, -1])
def test_n_must_be_positive(model, n):
    with pytest.raises(ValueError):
        sc.find_similar_champions('Zed', *model, n=n)


# --- Komut satırı ---

def test_cli_prints_the_requested_number_of_champions(capsys):
    sc.main(['wukong', '-n', '3'])
    assert len(capsys.readouterr().out.strip().splitlines()) == 4  # başlık + 3 satır


def test_cli_reports_unknown_champion(capsys):
    with pytest.raises(SystemExit) as error:
        sc.main(['Zedd'])
    assert error.value.code == 2
    assert 'Zed' in capsys.readouterr().err
