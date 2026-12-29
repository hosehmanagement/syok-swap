"""The movement job's graphics-card steps: load NVIDIA Kimodo (nv-tlabs/kimodo, Apache-2.0 code) with the small Qwen3 text
reader of ubaada/kimodo-qwen-adapter (Apache-2.0), from the files on the models Volume only, and Kimodo's own classes for the
path and the foot clean-up. Everything that needs no torch is in motion_core.py.

NOT PROVEN until the first real run: nothing here has been run; it was written from the two projects' source code.
"""
import json
import os
import tempfile
from pathlib import Path

MODEL_NAME = "Kimodo-SOMA-RP-v1.2"
ADAPTER_FOLDER = "kimodo-qwen3-0.6b-adapter"
READER_FOLDER = "Qwen3-Embedding-0.6B"


def has_foot_cleanup():
    """Kimodo's foot clean-up is a C++ extension built into the image; without it the movement is made anyway."""
    try:
        from motion_correction import motion_postprocess  # noqa: F401
        return True
    except ImportError as e:
        print("no foot clean-up:", e)
        return False


def checked(put):
    """peft puts the adapter's weights into the text reader and only REPORTS names that do not fit; the adapter's code drops that
    report. A reader without its adapter still answers, with movements that do not fit the words, so that must stop the run."""
    def put_and_check(model, weights, *args, **kwargs):
        report = put(model, weights, *args, **kwargs)
        unused = list(getattr(report, "unexpected_keys", None) or [])
        empty = [k for k in (getattr(report, "missing_keys", None) or []) if "lora_" in k]
        if not weights or unused or empty:
            raise RuntimeError(f"the text reader's adapter does not fit: {len(unused)} unused, {len(empty)} empty, e.g. "
                               f"{(unused + empty)[:2]}")
        return report
    return put_and_check


def load(folder):
    """The model with its text reader. `folder` = the "motion" folder of the models Volume."""
    folder = Path(folder)
    os.environ["CHECKPOINT_DIR"] = str(folder)             # kimodo then reads <folder>/<model name>, not Hugging Face
    from kimodo.model.load_model import load_model
    import kimodo_qwen_encoder
    kimodo_qwen_encoder.set_peft_model_state_dict = checked(kimodo_qwen_encoder.set_peft_model_state_dict)
    QwenKimodoEncoder = kimodo_qwen_encoder.QwenKimodoEncoder

    # The adapter names its base model by its Hugging Face id: point a copy of its config at the files on the Volume.
    adapter = Path(tempfile.mkdtemp(prefix="adapter-"))
    config = json.loads((folder / ADAPTER_FOLDER / "config.json").read_text())
    config["base_model_name_or_path"] = str(folder / READER_FOLDER)
    (adapter / "config.json").write_text(json.dumps(config))
    (adapter / "adapter.safetensors").symlink_to(folder / ADAPTER_FOLDER / "adapter.safetensors")
    reader = QwenKimodoEncoder.from_pretrained(adapter, device="cuda")
    return load_model(MODEL_NAME, device="cuda", text_encoder=reader)


def path_constraint(skeleton, frame_indices, xz):
    """Built the way kimodo builds one from its own files (frame numbers on the CPU, positions on the card)."""
    from kimodo.constraints import Root2DConstraintSet
    return Root2DConstraintSet.from_dict(skeleton, {"frame_indices": frame_indices, "smooth_root_2d": xz})


def seed(value):
    from kimodo.tools import seed_everything
    seed_everything(value)


def skeleton_of(model):
    """(joint names, T-pose joint positions) of the skeleton the model's output is on."""
    s = model.output_skeleton
    return list(s.bone_order_names), s.neutral_joints.detach().cpu().numpy()
