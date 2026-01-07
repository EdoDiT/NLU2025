from datetime import datetime
from pathlib import Path
from utils import AtisJointDataset, build_label_maps, load_atis_json
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from functions import *
from utils import *

INFERENCE_ONLY = False

if __name__ == "__main__":
    # Set up logs and environment
    now = datetime.now()
    log_name = f"log-part-1-{now.year:04d}-{now.month:02d}-{now.day:02d}.jsonl"
    device = 'cuda:0'
    MODEL_NAME = "bert-base-uncased"
    SEED = 42
    MAX_LEN = 50
    BATCH_SIZE = 128
    EPOCHS = 40
    LR = 5e-5
    WARMUP_RATIO = 0.1
    DROPOUT = 0.1
    WEIGHT_DECAY = 0.01

    DATA_DIR = Path("dataset/ATIS")
    TRAIN_JSON = DATA_DIR / "train.json"
    TEST_JSON = DATA_DIR / "test.json"

    # Load data
    train_raw = load_atis_json(TRAIN_JSON)
    test_raw = load_atis_json(TEST_JSON)

    # Label maps
    intent2id, id2intent, slot2id, id2slot = build_label_maps(train_raw, test_raw)
    print(f"Intents: {len(intent2id)} | Slots: {len(slot2id)}")

    # Tokenizer
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

    # Build datasets; take 500 examples as dev set (per paper); rest train
    full_train_ds = AtisJointDataset(train_raw, tokenizer, MAX_LEN, slot2id, intent2id)

    if len(full_train_ds) > 500:
        dev_size = 500
        train_size = len(full_train_ds) - dev_size
        train_ds, dev_ds = random_split(full_train_ds, [train_size, dev_size], generator=torch.Generator().manual_seed(SEED))
    else:
        # Fallback: 90/10 split if smaller
        dev_size = max(1, int(0.1 * len(full_train_ds)))
        train_size = len(full_train_ds) - dev_size
        train_ds, dev_ds = random_split(full_train_ds, [train_size, dev_size], generator=torch.Generator().manual_seed(SEED))

    test_ds = AtisJointDataset(test_raw, tokenizer, MAX_LEN, slot2id, intent2id)

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # Model
    model = JointBERT(MODEL_NAME, num_intents=len(intent2id), num_slots=len(slot2id), dropout=DROPOUT).to(device)

    # Optimizer & scheduler
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    num_training_steps = EPOCHS * len(train_loader)
    num_warmup_steps = int(WARMUP_RATIO * num_training_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps,
        num_training_steps
        )
    if not INFERENCE_ONLY:
        best_state, train_log = train_loop(
            model=model,
            train_loader=train_loader,
            dev_loader=dev_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            EPOCHS=EPOCHS,
            id2slot=id2slot,
            train_log=[]
            )
    else:
        print("Running inference only mode...")
        # Load model from bin folder
        script_dir = Path(__file__).parent
        bin_dir = script_dir / 'bin'
        model_path = bin_dir / 'NLU_part_2_best_model.pth'
        
        if model_path.exists():
            print(f"Loading model from {model_path}")
            best_state = torch.load(model_path, map_location=device)
            train_log = []
            print("Model loaded successfully")
        else:
            print(f"Warning: Model file not found at {model_path}")
            best_state = None
            train_log = []

    # Load best and test
    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, id2slot)
    torch.save(model.state_dict(), "NLU_part_2_best_model.pth")
    logs = {
        "train_log": train_log,
        "test_metrics": test_metrics
    }
    dump_log_entry(logs, log_file=log_name)
    print("\n=== Test Results (best dev slot F1 checkpoint) ===")
    print(f"Intent accuracy: {test_metrics['intent_acc']*100:.2f}%")
    print(f"Slot F1 (CoNLL): {test_metrics['slot_f1']*100:.2f}%")