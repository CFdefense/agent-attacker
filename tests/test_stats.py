from stats import cohens_kappa, expected_score, paired_flips, pick_threshold


def test_paired_flips_uses_common_ids_only() -> None:
    a = {"p1": True, "p2": True, "p3": False, "p4": False, "only_a": True}
    b = {"p1": True, "p2": False, "p3": True, "p4": False, "only_b": True}
    assert paired_flips(a, b) == {
        "n_common": 4,
        "both": 1,
        "a_only": 1,
        "b_only": 1,
        "neither": 1,
    }


def test_kappa_known_value_and_undefined_cases() -> None:
    assert cohens_kappa([True, True, False, False], [True, False, False, False]) == 0.5
    assert cohens_kappa([], []) is None
    assert cohens_kappa([True, True], [True, True]) is None  # chance agreement is 1


def test_pick_threshold_ties_go_to_the_lowest_candidate() -> None:
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [False, False, True, True]
    assert pick_threshold(scores, labels, [0.25, 0.5, 0.75]) == 0.25


def test_expected_score_is_zero_to_one() -> None:
    assert expected_score([1, 0, 0, 0, 0]) == 0.0
    assert expected_score([0, 0, 0, 0, 1]) == 1.0
    assert abs(expected_score([0.2] * 5) - 0.5) < 1e-9
