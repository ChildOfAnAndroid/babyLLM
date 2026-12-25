"""Every layer's recorded stats reach the terminal printout, under a section of their own."""
import re
from pathlib import Path

import config

ROOT = Path(__file__).resolve().parents[1]
SHOWN = set(config.mostImportantStats)


def written_keys(path, prefix):
    """Stat names a source file writes as plain string keys with this prefix."""
    text = (ROOT / path).read_text()
    return set(re.findall(r'"(' + prefix + r'[A-Za-z0-9_]+)"', text))


def sections():
    text = (ROOT / "school/staffroom/calligraphist.py").read_text()
    block = text[text.index("self.statSections = ["):text.index("return", text.index("self.statSections = ["))]
    return [re.compile(p) for p in re.findall(r're\.compile\(r"([^"]+)"\)', block)]


def test_every_scratchpad_stat_is_shown():
    keys = {k for k in written_keys("brain/LAYERS/scratchpad.py", "SCRATCH_")}
    assert keys and keys <= SHOWN, sorted(keys - SHOWN)


def test_every_chronology_stat_is_shown():
    keys = written_keys("babyLLM.py", "AR_")
    assert {"AR_recall_norm", "AR_expected_sense_mean"} <= keys
    assert keys <= SHOWN, sorted(keys - SHOWN)


def test_tangling_stats_are_shown_under_the_names_tangling_writes():
    text = (ROOT / "brain/LAYERS/tangling.py").read_text()
    assert 'f"MINI_TANGLE_{stage_name}_gate"' in text
    for stage in ("embed", "neuron", "memory"):
        assert f"MINI_TANGLE_{stage}_gate" in SHOWN
        assert f"MINI_TANGLE_{stage}_norm" in SHOWN


def test_sense_head_char_path_and_gradient_stats_are_shown():
    wanted = {
        "L_sens_logit_absmax", "L_sensPupil_w_norm", "B_charEmbed_OUT_norm",
        "B_charProj_W_norm", "B_blendChar", "B_selfVoiceTrust", "B_gradNormPreClip",
        "B_floatMemory2Length", "7L_5_logitNorm_weight_norm", "7B_x_FINALlogits_norm",
        "SCRATCH_read_temperature", "G_window_tangling_log10", "G_window_short_log10",
    }
    assert wanted <= SHOWN, sorted(wanted - SHOWN)
    for key in wanted - {"SCRATCH_read_temperature"}:
        assert f'"{key}"' in (ROOT / "babyLLM.py").read_text() or key.startswith(("G_", "7L_"))


def test_neuron_stats_reach_the_tutor():
    tutor = (ROOT / "school/staffroom/tutor.py").read_text()
    assert "interneuronNetwork.neurons" in tutor
    assert "3N_x_actOut_norm" in SHOWN


def test_new_stats_land_in_a_named_section_not_misc():
    patterns = sections()
    for key in ("AR_braid_norm", "MINI_TANGLE_embed_gate", "G_window_long_log10",
                "SCRATCH_read_temperature", "L_sens_logit_std", "B_selfVoiceTrust",
                "7L_5_logitNorm_bias_norm", "3N_x_actOut_norm"):
        assert any(p.match(key) for p in patterns), key


def section_of(key):
    from school.staffroom.calligraphist import S_OUTPUT
    out = S_OUTPUT.__new__(S_OUTPUT)
    S_OUTPUT.__init__(out, _counsellor=None)
    return next((label for label, p in out.statSections if p.match(key)), "TRAINING STATS")


def test_stats_sit_with_their_own_kind():
    assert section_of("B_charEmbed_W_norm") == "CHARACTER STATS"
    assert section_of("B_blendPixel") == "CHARACTER STATS"
    assert section_of("B_sensory_gate") == "SENSORY BUS STATS"
    assert section_of("S_noise_delta") == "SENSORY BUS STATS"
    assert section_of("L_sens_logit_absmax") == "SENSE HEAD STATS"
    assert section_of("L_sensoryLoss") == "LOSS STATS"
    assert section_of("logitMax") == "LOGIT STATS"
    assert section_of("7B_x_FINALlogits_norm") == "LOGIT STATS"
    assert section_of("B_gradClip") == "GRADIENT STATS"
    assert section_of("G_window_long_log10") == "GRADIENT STATS"
    assert section_of("B_temperature") == "BABYLLM STATS"
    assert section_of("LR") == "TRAINING STATS"


def test_columns_never_strand_a_heading():
    from school.staffroom.calligraphist import pack_stat_columns
    sizes = [3, 7, 2, 14, 5, 9, 1, 40, 6, 4, 11, 8]
    blocks = [(f"S{i}", [f"S{i}.{j}" for j in range(n)]) for i, n in enumerate(sizes)]
    columns = pack_stat_columns(blocks, 5, lambda label, cont: f"#{label}{'+' if cont else ''}", "")
    assert len(columns) <= 5
    seen = []
    for column in columns:
        assert column[0].startswith("#"), column[:2]       # every column opens with a heading
        assert not column[-1].startswith("#")              # no heading at the foot
        for i, cell in enumerate(column):
            if cell.startswith("#"):
                assert i == 0 or column[i - 1] == ""      # a gap before each heading
            elif cell:
                seen.append(cell)
    assert seen == [c for _, cells in blocks for c in cells]  # nothing lost, order kept
