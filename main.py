import argparse

from runner import Runner

data_config_path = './config/dataset.yaml'
model_config_path = './config/model.yaml'


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_config_path', type=str, required=False, default=data_config_path,
                        help='Path of dataset configuration yaml.')
    parser.add_argument('-d', '--dataset', nargs='+', required=True,
                        help='List of activated dataset name.')
    parser.add_argument('--model_config_path', type=str, required=False, default=model_config_path,
                        help='Path of model configuration yaml.')

    parser.add_argument('--seed', type=int, required=False, default=1037,
                        help='Random seed in the config file.')
    parser.add_argument('--gpu', type=int, required=False, default=0,
                        help='GPU id in the config file.')

    parser.add_argument('--load_model_path', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--evaluate_only', action='store_true')

    parser.add_argument('--epoch', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--opt_lr', type=float, default=None)
    parser.add_argument('--lora_lr', type=float, default=None)
    parser.add_argument('--model_name', type=str, default=None)
    parser.add_argument('--peft_type', choices=['lora', 'freeze'], default=None)
    parser.add_argument('--type_embeddings_path', type=str, default=None)
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--text_encoder_path', type=str, default=None)

    # Gating ablation & loss-weight CLI overrides
    parser.add_argument(
        '--gate_mode',
        choices=['full', 'ct_history', 'innovation_only', 'linear_scalar', 'fixed_add', 'no_text'],
        default=None,
        help='Ablation preset for history awareness and text innovation.'
    )
    parser.add_argument('--dynamic_gate_reg_ratio', type=float, default=None)
    parser.add_argument('--innov_loss_weight', type=float, default=None)
    parser.add_argument('--type_loss_weight', type=float, default=None)
    parser.add_argument('--time_loss_weight', type=float, default=None)
    parser.add_argument('--text_aux_loss_weight', type=float, default=None)

    args = parser.parse_args()

    runner = Runner(args)
    runner.run()


if __name__ == '__main__':
    main()
