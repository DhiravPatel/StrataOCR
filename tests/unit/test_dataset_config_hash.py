"""Published synthetic datasets keep their recorded config hash when a generator gains an off-by-default option: the
RC builder reuses a dataset only if the hash matches."""

from strataocr.synthetic.crops import CropsConfig, config_dict


def _cfg(**kw) -> CropsConfig:
    return CropsConfig(dataset={"id": "d", "name": "n", "description": "x"}, output_dir="o", languages={"en": 1.0},
                       pages={"train": 1}, **kw)


def test_unset_options_are_left_out_of_the_recorded_config():
    off = config_dict(_cfg())
    assert "upright_tall_words" not in off and "long_s" not in off
    assert config_dict(_cfg(upright_tall_words=True))["upright_tall_words"] is True
    assert CropsConfig.model_validate(off) == _cfg()
