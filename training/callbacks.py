import logging
from pathlib import Path
from transformers import TrainerCallback
logger = logging.getLogger(__name__)

class SaveConfigCallback(TrainerCallback):

    def on_save(self, args, state, control, **kwargs):
        model = kwargs.get('model')
        if model is None:
            return
        config_to_save = None
        if hasattr(model, 'config'):
            config_to_save = model.config
        elif hasattr(model, 'bert') and hasattr(model.bert, 'config'):
            config_to_save = model.bert.config
        if config_to_save is None:
            return
        for checkpoint_dir in Path(args.output_dir).glob('checkpoint-*'):
            if checkpoint_dir.is_dir():
                config_path = checkpoint_dir / 'config.json'
                if not config_path.exists():
                    try:
                        config_to_save.save_pretrained(checkpoint_dir)
                    except Exception:
                        pass
