import pickle
import types

from omegaconf import OmegaConf

import hydra
import torch

import plan


class RESPAUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("models."):
            module = "respa_models." + module.removeprefix("models.")
        return super().find_class(module, name)


def load_respa(model_ckpt, train_cfg, num_action_repeat, device, **_):
    checkpoint = model_ckpt
    config = OmegaConf.load(checkpoint.parent.parent / "hydra.yaml")
    for field in ("frameskip", "num_action_repeat", "concat_dim", "img_size"):
        if config[field] != train_cfg[field]:
            raise ValueError(f"Incompatible {field}: {config[field]} versus {train_cfg[field]}")

    isolated_pickle = types.ModuleType("respa_pickle")
    isolated_pickle.__dict__.update(pickle.__dict__, Unpickler=RESPAUnpickler)
    saved = torch.load(checkpoint, map_location="cpu", pickle_module=isolated_pickle, weights_only=False)
    encoder = saved.get("encoder")
    if encoder is None:
        config.encoder._target_ = config.encoder._target_.replace("models.", "respa_models.", 1)
        encoder = hydra.utils.instantiate(config.encoder)
    config.model._target_ = config.model._target_.replace("models.", "respa_models.", 1)
    model = hydra.utils.instantiate(
        config.model,
        encoder=encoder,
        proprio_encoder=saved["proprio_encoder"],
        action_encoder=saved["action_encoder"],
        predictor=saved["predictor"],
        decoder=None,
        proprio_dim=config.proprio_emb_dim,
        action_dim=config.action_emb_dim,
        concat_dim=config.concat_dim,
        num_action_repeat=num_action_repeat,
        num_proprio_repeat=config.num_proprio_repeat,
    )
    print(f"Loaded RESPA checkpoint {checkpoint}", flush=True)
    model.to(device)
    model.eval()
    return model


@hydra.main(config_path="conf", config_name="plan", version_base="1.1")
def main(cfg):
    plan.load_model = load_respa
    if cfg.model_name == "respa_wall":
        from skip_final import install

        install()
    plan.main.__wrapped__(cfg)


if __name__ == "__main__":
    main()
