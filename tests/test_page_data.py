import pytest

from fcn3_interp.page_data import with_data

PAGE = "<p>intro</p><script>/*SUN-RESULTS-START*/window.SUN_RESULTS = null;/*SUN-RESULTS-END*/</script><p>outro</p>"


def test_new_numbers_replace_the_old_ones_and_leave_the_rest_of_the_page_alone():
    updated = with_data(with_data(PAGE, {"slope": 1.0}), {"slope": 1.05})
    assert 'window.SUN_RESULTS = {"slope":1.05};' in updated
    assert '"slope":1.0}' not in updated
    assert updated.startswith("<p>intro</p>") and updated.endswith("<p>outro</p>")


def test_a_page_without_a_place_for_the_numbers_is_rejected():
    with pytest.raises(ValueError, match="SUN-RESULTS-START"):
        with_data("<p>no data block</p>", {})
