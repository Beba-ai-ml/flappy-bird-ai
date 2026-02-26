import argparse
import yaml
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Flappy Bird AI')
    parser.add_argument('--mode', choices=['train', 'watch', 'play'], default='train')
    parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
    parser.add_argument('--session', type=str, default='default')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    # Load config
    if args.config:
        config_path = Path(args.config)
    else:
        config_path = Path(f"config/dqn_{args.model}.yaml")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    config['model_type'] = args.model
    if args.device != 'auto':
        config['device'] = args.device

    if args.mode == 'train':
        from src.train import train
        train(config, args.session, args.resume)

    elif args.mode == 'watch':
        from src.watch import watch
        if not args.checkpoint:
            # Find best_model in session
            session_dir = Path(f"checkpoints/session_{args.session}")
            args.checkpoint = str(session_dir / "best_model.pt")
        watch(config, args.checkpoint)

    elif args.mode == 'play':
        from src.play import play
        play()


if __name__ == '__main__':
    main()
