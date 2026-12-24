# imports
from datetime import datetime
from pathlib import Path

from src.config import ModelConfig, LoraConfig, GSPOConfig, EngineConfig, PrintConfig, TrainerConfig
from src.dataloader import SimdBenchDataset, SimdBenchDataLoader
# from src.engine import UnifiedPolicyEngine
from src.trainer import MultiTurnRLTrainer
from src.verification.exclusions import use_for_rl


if __name__ == "__main__":
    # A. Configuration
    # Use a small model and short sequence for quick testing
    model_cfg = ModelConfig(
        model_name="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        max_seq_length=4096
    )

    lora_cfg = LoraConfig(
    )

    engine_cfg = EngineConfig(
        model = model_cfg,
        lora = lora_cfg,
        debug = True,
        lr=5e-5
    )

    gspo_cfg = GSPOConfig(
        clip_ratio=0.2
    )

    # every run writes to its own folder; output/ is ignored by Git
    run_dir = Path("output") / datetime.now().strftime("%Y%m%d-%H%M%S")
    solutions_dir = run_dir / "solutions"
    solutions_dir.mkdir(parents=True)

    print_cfg = PrintConfig(
        metrics_save_path=str(run_dir / "metrics.csv"),
        coverage_log_path=str(run_dir / "coverage.jsonl"),
        sol_save_path=str(solutions_dir)
    )

    trainer_cfg = TrainerConfig(
        engine=engine_cfg,
        gspo=gspo_cfg,
        print_config=print_cfg,
        epochs=1,                # 1 Epoch for testing
        max_turns=1,             # Single turn per math problem
        parallel_trajectories=2, # Batch size of 2
        max_new_tokens=512,       # Short generation
        temperature=0.8,
        debug=True
    )

    # B. Initialize Engine (GPU)
    # print(">>> Initializing Engine...")
    # engine = UnifiedPolicyEngine(
    #     model_name=model_cfg.model_name,
    #     max_seq_length=model_cfg.max_seq_length,
    #     learning_rate=trainer_cfg.lr,
    #     fast_inference=False # ENABLE optimization
    # )

    # C. Initialize Trainer
    # We need to curry/partial the functions if they need extra data (like ground truth)
    # But for this simple test, we will assume the environment handles it or use simple closures.

    # Creating a closure for verify_fn to handle ground truth is tricky in a batch list.
    # Instead, we will look at how your Trainer 'evaluate_response' works.
    # It passes (response, turn).
    # We will assume a simple "Length Reward" for this pure pipeline test
    # to avoid complex prompt/answer matching logic in the main file.

    print(">>> Initializing Trainer...")
    trainer = MultiTurnRLTrainer(
        config=trainer_cfg,
    )

    # D. Data
    dataset = SimdBenchDataset('data/processed/simd-all-fixed-avx.jsonl', keep=use_for_rl)
    dataloader = SimdBenchDataLoader(dataset)

    # E. Run
    print(">>> Starting Training Loop...")
    trainer.train(dataloader)

    print(">>> Training Complete. Saving Adapter...")
    adapter_dir = run_dir / "adapter"
    trainer.engine.save_model(str(adapter_dir))
    print(f">>> Saved to '{adapter_dir}'")
