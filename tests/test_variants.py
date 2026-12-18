"""The variant registry: one name per variant, and the pairs the paper's comparisons rest on."""
import pytest

from syntofi.model.variants import MAIN, VARIANTS, resolve


def test_main_comparison_cheapest_first():
    assert list(MAIN) == ["historical_profile", "xgboost", "mlp", "mlp_prior",
                          "graphsage", "turngnn", "syntofi_zeroshot", "syntofi"]


def test_same_prior_in_two_architectures():
    """The prior's value is read from two pairs: TurnGNN with and without it, the MLP with and without it."""
    assert resolve("syntofi").pretrained and not resolve("turngnn").pretrained
    assert resolve("mlp_prior").pretrained and not resolve("mlp").pretrained
    assert (resolve("syntofi").model_kind, resolve("mlp_prior").model_kind) == ("gnn", "mlp")


def test_unknown_variant_raises():
    with pytest.raises(KeyError, match="not a variant"):
        resolve("unknown_variant")


def test_names_are_unique_across_main_and_extra():
    assert len(VARIANTS) == 20
