from assistant import universe as u


def test_gpw_includes_mid_and_small_caps():
    assert len(u.PL) == len(set(u.PL))
    assert set(u.WIG20) <= set(u.PL)
    assert set(u.MWIG40) <= set(u.PL)
    assert set(u.SWIG80) <= set(u.PL)
    assert len(u.PL) >= 100
    assert all(t.endswith(".WA") for t in u.PL)


def test_build_universe_pl_variants():
    full = u.build_universe(["pl"])
    only20 = u.build_universe(["pl20"])
    assert set(full.values()) == {"pl"} and set(only20.values()) == {"pl"}
    assert set(only20) == set(u.WIG20)
    assert len(full) == len(u.PL)
    assert u.build_universe(["xx"]) == {}
