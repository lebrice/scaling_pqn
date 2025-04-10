import hydra
from omegaconf import OmegaConf
from purejaxql.pqn_rnn_craftax import make_train, single_run, tune

__all__ = ["make_train", "main"]


@hydra.main(version_base=None, config_path="./configs", config_name="ugly_baseline")
def main(config):
    config = OmegaConf.to_container(config)
    print("Config:\n", OmegaConf.to_yaml(config))
    if config["HYP_TUNE"]:
        tune(config)
    else:
        single_run(config)


if __name__ == "__main__":
    main()
