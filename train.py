from helper_functions import *

# -------------------------------------------
# Config
# -------------------------------------------

with open("conf/config.yaml", 'r') as f:
    config = yaml.safe_load(f)
    MODEL_NAME = config.get("model_name", "nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0")
    DATASET_NAME = config.get("dataset", "RetaSy/quranic_audio_dataset")
    RELOAD_DATASET = config.get("reload_dataset", False)  # set to True if you want to reprocess the dataset and create new manifests
    DATA_DIR = config.get("data_dir", "./quran_data")
    MANIFEST_DIR = config.get("manifest_dir", "./manifests")
    TRAIN_SAMPLES = config.get("TRAIN_SAMPLES", None) 
    VAL_SAMPLES = config.get("VAL_SAMPLES", None)
    TRAIN_MAINIFEST = config.get("train_mamifest", "train_manifest.json")
    VALIDATION_MANIFEST = config.get("validation_manifest", "validation_manifest.json")

    # Training config
    train_sample_rate = config.get("train_sample_rate", 16000)
    train_batch_size = config.get("train_batch_size", 8 if torch.cuda.is_available() else 2)
    train_num_workers = config.get("train_num_workers", 0)
    train_shuffle = config.get("train_shuffle", True)
    train_is_tarred = config.get("train_is_tarred", False)
    train_tarred_audio_filepaths = config.get("train_tarred_audio_filepaths", None)
    train_dir = config.get("train_dir", None)

    # Validation config
    val_sample_rate = config.get("val_sample_rate", 16000)
    val_batch_size = config.get("val_batch_size", 8 if torch.cuda.is_available() else 2)
    val_num_workers = config.get("val_num_workers", 4)
    val_shuffle = config.get("val_shuffle", False)
    val_is_tarred = config.get("val_is_tarred", False)
    val_tarred_audio_filepaths = config.get("val_tarred_audio_filepaths", None)
    val_dir = config.get("val_dir", None)

    # Optimizer config
    optimizer_name_ = config.get("optimizer_name", "adamw")
    lr_ = config.get("lr", 0.001)
    weight_decay_ = config.get("weight_decay", 0.0)
    betas_ = config.get("betas", (0.9, 0.999))

    # Learning rate scheduler
    lr_policy_ = config.get("lr_policy", "CosineAnnealing")
    warmup_steps_ = config.get("warmup_steps", 1000)
    min_lr_ = float(config.get("min_lr", 1e-6))


# -------------------------------------------

train_manifest_path = os.path.join(MANIFEST_DIR, TRAIN_MAINIFEST)
val_manifest_path = os.path.join(MANIFEST_DIR, VALIDATION_MANIFEST)

os.makedirs(MANIFEST_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.environ["DISABLE_TQDM"] = "true" 


if RELOAD_DATASET:
    os.makedirs(MANIFEST_DIR, exist_ok=True)

    # Load dataset
    print("Loading dataset...")
    ds = load_dataset("RetaSy/quranic_audio_dataset", 
                        verification_mode="no_checks", 
                        streaming=True)

    train_manifest = export_split(ds, "train", 
                                    os.path.join(DATA_DIR, "train"), 
                                    max_items=TRAIN_SAMPLES)

    print(f"Available splits: {list(ds.keys())}")
    
    # Check for validation split
    val_split_name = "validation"
    if "validation" in ds:
        val_split_name = "validation"
    elif "test" in ds:
        val_split_name = "test"
    elif "dev" in ds:
        val_split_name = "dev"
    else:
        # Create validation split from train
        print("Creating validation split from train...")
        # Since it's a streaming dataset (or not?), we handle it carefully.
        # Actually we set streaming=True in load_dataset call in train.py (line 66)
        # But wait, looking at line 66: streaming=True.
        # IterableDataset from streaming=True doesn't support simple slicing/splitting easily like Dataset.
        # We need to use take/skip.
        
        # However, export_split simply iterates. 
        # We can just iterate the same ds['train'] but use different ranges?
        # But export_split consumes the iterator. 
        # If we use streaming=True, we can't easily "split" without reshuffling or skipping.
        
        # Strategy: 
        # 1. Use ds['train'] for both.
        # 2. For train_manifest, we take items 0 to TRAIN_SAMPLES.
        # 3. For val_manifest, we take items TRAIN_SAMPLES to TRAIN_SAMPLES + VAL_SAMPLES.
        # This requires export_split to support skipping or starting offset.
        
        # Let's modify export_split later? 
        # Or simpler: Just use independent iterators with skipping in export_split is too slow for streaming if we skip 1000s.
        # But TRAIN_SAMPLES is small (100) and VAL_SAMPLES is 10.
        # So we can just skip.
        
        val_split_name = "train" # Reuse train split
        # We need to tell export_split to skip first TRAIN_SAMPLES items.
        
        # But wait, the current export_split doesn't support 'skip'.
        # I should add 'skip' parameter to export_split.
        pass

    # Update export_split calls
    # For training:
    train_manifest = export_split(ds, "train", 
                                    os.path.join(DATA_DIR, "train"), 
                                    max_items=TRAIN_SAMPLES)
                                    
    # For validation:
    # If we are reusing "train" split, we need to skip the used samples.
    skip_samples = 0
    if val_split_name == "train":
         skip_samples = TRAIN_SAMPLES if TRAIN_SAMPLES else 0
         print(f"Validation will skip first {skip_samples} samples from train split.")

    val_manifest = export_split(ds, val_split_name, 
                                os.path.join(DATA_DIR, "validation"), 
                                max_items=VAL_SAMPLES,
                                skip_items=skip_samples)

    save_manifest(train_manifest, train_manifest_path)
    save_manifest(val_manifest, val_manifest_path)





    # -------------------------
# Load model configuration
# -------------------------
print("\nLoading model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
has_gpu = torch.cuda.is_available()

print(f"CUDA available: {has_gpu}") # will be usefule once uploaded on collab
if has_gpu:
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")


model_name = os.environ.get("MODEL", MODEL_NAME)
print(f"Using model: {model_name}")

model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained(
    model_name, map_location=device
)

# -------------------------
# Update model configuration
# -------------------------
with open_dict(model.cfg):
    # Training dataset config
    model.cfg.train_ds.manifest_filepath = train_manifest_path  # replace with your path
    model.cfg.train_ds.sample_rate = train_sample_rate
    model.cfg.train_ds.batch_size = train_batch_size
    model.cfg.train_ds.shuffle = train_shuffle
    model.cfg.train_ds.is_tarred = train_is_tarred
    model.cfg.train_ds.tarred_audio_filepaths = train_tarred_audio_filepaths
    model.cfg.tokenizer.dir = train_dir
    model.cfg.train_ds.num_workers = train_num_workers  

    # Validation dataset config
    model.cfg.validation_ds.manifest_filepath = val_manifest_path  # replace with your path
    model.cfg.validation_ds.sample_rate = val_sample_rate
    model.cfg.validation_ds.batch_size = val_batch_size
    model.cfg.validation_ds.num_workers = val_num_workers
    model.cfg.validation_ds.shuffle = val_shuffle
    model.cfg.validation_ds.is_tarred = val_is_tarred
    model.cfg.validation_ds.tarred_audio_filepaths = val_tarred_audio_filepaths

    # Disable test dataset
    if hasattr(model.cfg, "test_ds"):
        model.cfg.test_ds.manifest_filepath = None

    # Optimizer configuration
    model.cfg.optim.name = optimizer_name_
    model.cfg.optim.lr = lr_
    model.cfg.optim.betas = betas_
    model.cfg.optim.weight_decay = weight_decay_

    # Learning rate scheduler
    model.cfg.optim.sched.name = lr_policy_
    model.cfg.optim.sched.warmup_steps = warmup_steps_
    model.cfg.optim.sched.min_lr = min_lr_

# -------------------------
# Setup data loaders & optim
# -------------------------
model.setup_training_data(model.cfg.train_ds)
model.setup_validation_data(model.cfg.validation_ds)
model.setup_optimization()

# -------------------------
# Configure PyTorch Lightning trainer
# -------------------------
if has_gpu:
    trainer = pl.Trainer(
        devices=1,
        accelerator="gpu",
        max_epochs=50,
        val_check_interval=1.0,
        gradient_clip_val=1.0,
        accumulate_grad_batches=1,
        precision="16-mixed",
        log_every_n_steps=10,
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        logger=False,  
    )
else:
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=50,
        val_check_interval=1.0,
        gradient_clip_val=1.0,
        accumulate_grad_batches=2,
        log_every_n_steps=10,
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        logger=False,   
    )

if not hasattr(trainer, 'barebones'):
    trainer.barebones = False

# Set the trainer for the model
model.set_trainer(trainer)

# -------------------------
# Start training
# -------------------------
print("\nStarting training...")
print(f"Training on: {device}")
trainer.fit(model)

# -------------------------
# Save final model
# -------------------------
print("\nSaving final model...")
model.save_to("./final_model.nemo")
print("Training complete")