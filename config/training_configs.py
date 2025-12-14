"""
Training configurations for curriculum learning research
COMPREHENSIVE EXPERIMENTAL DESIGN (Dec 12, 2025)

3 Data Sources:
- Real (Clean): 50,600 images
- Synthetic S1_diverse: 100,000 images (5 styles, newly generated)
- Weak N1 (Random): 78,073 images (25% random noise)

15 Strategies Total:
- 7 Baselines (single/two-source combinations + all-mixed)
- 8 Curriculum (4 orderings × 2 versions: additive vs sequential)

Fair Sample Budget: ~3.0M samples per strategy
"""

# Dataset sizes
REAL_DATASET_SIZE = 50600       # Clean labeled subset
SYNTHETIC_DATASET_SIZE = 100000  # S1_diverse (5 styles, 1000 per class)
WEAK_DATASET_SIZE = 78073        # N1 random weak labels (25% noise)
FULL_REAL_DATASET_SIZE = 128673  # Full real dataset before clean/weak split

# Combined stage sizes
EPOCH_SIZE_REAL = REAL_DATASET_SIZE                                      # 50.6K
EPOCH_SIZE_SYNTHETIC = SYNTHETIC_DATASET_SIZE                            # 100K
EPOCH_SIZE_WEAK = WEAK_DATASET_SIZE                                      # 78K
EPOCH_SIZE_REAL_SYNTH = REAL_DATASET_SIZE + SYNTHETIC_DATASET_SIZE       # 150.6K
EPOCH_SIZE_REAL_WEAK = REAL_DATASET_SIZE + WEAK_DATASET_SIZE            # 128.6K
EPOCH_SIZE_SYNTH_WEAK = SYNTHETIC_DATASET_SIZE + WEAK_DATASET_SIZE      # 178K
EPOCH_SIZE_ALL = REAL_DATASET_SIZE + SYNTHETIC_DATASET_SIZE + WEAK_DATASET_SIZE  # 228.6K


def get_config(strategy_name: str) -> dict:
    """
    Get training configuration for a specific strategy

    Args:
        strategy_name: One of B1-B7, C1-Add, C1-Sep, C2-Add, C2-Sep, C3-Add, C3-Sep, C4-Add, C4-Sep, B3-N2, B5-N2

    Returns:
        dict with training configuration
    """
    if strategy_name not in STRATEGY_CONFIGS:
        raise ValueError(f"Unknown strategy: {strategy_name}. "
                        f"Available: {list(STRATEGY_CONFIGS.keys())}")
    return STRATEGY_CONFIGS[strategy_name]


STRATEGY_CONFIGS = {
    # ========================================================================
    # GROUP 1: SINGLE SOURCE BASELINES
    # Question: What's the individual value of each data source?
    # ========================================================================

    'B1': {
        'name': 'B1_Real_only',
        'stage_epochs': [60],  # 60 × 50.6K = 3.036M
        'total_sample_budget': 60 * REAL_DATASET_SIZE,
        'description': 'Real-only baseline (already trained, keep for reference)',
        'data_sources': [
            {'stage': 1, 'real': REAL_DATASET_SIZE, 'synthetic': 0, 'weak': 0}
        ],
        'hypothesis': 'Upper bound with clean data; limited by dataset size'
    },

    'B2': {
        'name': 'B2_Synth_only',
        'stage_epochs': [30],  # 30 × 100K = 3.0M
        'total_sample_budget': 30 * SYNTHETIC_DATASET_SIZE,
        'description': 'Synthetic-only baseline (100K S1_diverse)',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0}
        ],
        'hypothesis': 'Can diverse synthetic alone bridge domain gap?'
    },

    'B3': {
        'name': 'B3_Weak_only',
        'stage_epochs': [38],  # 38 × 78K = 2.964M
        'total_sample_budget': 38 * WEAK_DATASET_SIZE,
        'description': 'Weak-only baseline (78K N1 random noise)',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'How much does 25% random noise hurt performance?'
    },

    # ========================================================================
    # GROUP 2: TWO-SOURCE COMBINATIONS
    # Question: How do data sources complement each other?
    # ========================================================================

    'B4': {
        'name': 'B4_Real+Synth',
        'stage_epochs': [20],  # 20 × 150.6K = 3.012M
        'total_sample_budget': 20 * EPOCH_SIZE_REAL_SYNTH,
        'description': 'Real + Synthetic mixed uniformly',
        'data_sources': [
            {'stage': 1, 'real': REAL_DATASET_SIZE, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0}
        ],
        'hypothesis': 'Does large synthetic help small real dataset?'
    },

    'B5': {
        'name': 'B5_Real+Weak',
        'stage_epochs': [23],  # 23 × 128.6K = 2.958M
        'total_sample_budget': 23 * EPOCH_SIZE_REAL_WEAK,
        'description': 'Real + Weak mixed uniformly',
        'data_sources': [
            {'stage': 1, 'real': REAL_DATASET_SIZE, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Can clean data compensate for noisy labels?'
    },

    'B6': {
        'name': 'B6_Synth+Weak',
        'stage_epochs': [17],  # 17 × 178K = 3.026M
        'total_sample_budget': 17 * EPOCH_SIZE_SYNTH_WEAK,
        'description': 'Synthetic + Weak mixed uniformly',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Can synthetic help when learning from noise?'
    },

    # ========================================================================
    # GROUP 3: ALL SOURCES MIXED (Baseline for curriculum)
    # ========================================================================

    'B7': {
        'name': 'B7_AllMixed',
        'stage_epochs': [13],  # 13 × 228.6K = 2.972M
        'total_sample_budget': 13 * EPOCH_SIZE_ALL,
        'description': 'All data mixed uniformly from start',
        'data_sources': [
            {'stage': 1, 'real': REAL_DATASET_SIZE, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Baseline for curriculum - does ordering matter?'
    },

    # ========================================================================
    # GROUP 4: CURRICULUM - ADDITIVE (cumulative stages)
    # Question: Does gradually adding data sources help?
    # ========================================================================

    'C1-Add': {
        'name': 'C1_Real→Synth→Weak_Additive',
        'stage_epochs': [10, 8, 6],  # 10×50.6K + 8×150.6K + 6×228.6K = 3.083M
        'total_sample_budget': (10 * EPOCH_SIZE_REAL) + (8 * EPOCH_SIZE_REAL_SYNTH) + (6 * EPOCH_SIZE_ALL),
        'description': 'Additive: Real → Real+Synth → All',
        'data_sources': [
            {'stage': 1, 'real': REAL_DATASET_SIZE, 'synthetic': 0, 'weak': 0},
            {'stage': 2, 'real': REAL_DATASET_SIZE, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0},
            {'stage': 3, 'real': REAL_DATASET_SIZE, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Standard curriculum - clean foundation, gradually scale'
    },

    'C2-Add': {
        'name': 'C2_Synth→Real→Weak_Additive',
        'stage_epochs': [7, 7, 6],  # 7×100K + 7×150.6K + 6×228.6K = 3.126M
        'total_sample_budget': (7 * EPOCH_SIZE_SYNTHETIC) + (7 * EPOCH_SIZE_REAL_SYNTH) + (6 * EPOCH_SIZE_ALL),
        'description': 'Additive: Synth → Synth+Real → All',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0},
            {'stage': 2, 'real': REAL_DATASET_SIZE, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0},
            {'stage': 3, 'real': REAL_DATASET_SIZE, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Pretrain on large diverse data, adapt to real, scale with weak'
    },

    'C3-Add': {
        'name': 'C3_Weak→Synth→Real_Additive',
        'stage_epochs': [10, 6, 6],  # 10×78K + 6×178K + 6×228.6K = 3.220M
        'total_sample_budget': (10 * EPOCH_SIZE_WEAK) + (6 * EPOCH_SIZE_SYNTH_WEAK) + (6 * EPOCH_SIZE_ALL),
        'description': 'Additive: Weak → Weak+Synth → All',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE},
            {'stage': 2, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': WEAK_DATASET_SIZE},
            {'stage': 3, 'real': REAL_DATASET_SIZE, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Quality progression: noisy → clean synthetic → clean real'
    },

    'C4-Add': {
        'name': 'C4_Synth→Weak→Real_Additive',
        'stage_epochs': [7, 6, 6],  # 7×100K + 6×178K + 6×228.6K = 3.140M
        'total_sample_budget': (7 * EPOCH_SIZE_SYNTHETIC) + (6 * EPOCH_SIZE_SYNTH_WEAK) + (6 * EPOCH_SIZE_ALL),
        'description': 'Additive: Synth → Synth+Weak → All',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0},
            {'stage': 2, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': WEAK_DATASET_SIZE},
            {'stage': 3, 'real': REAL_DATASET_SIZE, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Features → robustness → clean refinement'
    },

    # ========================================================================
    # GROUP 5: CURRICULUM - SEQUENTIAL (separate stages)
    # Question: Is sequential learning better than mixing?
    # ========================================================================

    'C1-Sep': {
        'name': 'C1_Real→Synth→Weak_Sequential',
        'stage_epochs': [13, 13, 13],  # 13×50.6K + 13×100K + 13×78K = 2.973M
        'total_sample_budget': (13 * EPOCH_SIZE_REAL) + (13 * EPOCH_SIZE_SYNTHETIC) + (13 * EPOCH_SIZE_WEAK),
        'description': 'Sequential: Real ONLY → Synth ONLY → Weak ONLY',
        'data_sources': [
            {'stage': 1, 'real': REAL_DATASET_SIZE, 'synthetic': 0, 'weak': 0},
            {'stage': 2, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0},
            {'stage': 3, 'real': 0, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Clean → features → robustness (sequential skill building)'
    },

    'C2-Sep': {
        'name': 'C2_Synth→Real→Weak_Sequential',
        'stage_epochs': [13, 13, 13],  # 13×100K + 13×50.6K + 13×78K = 2.973M
        'total_sample_budget': (13 * EPOCH_SIZE_SYNTHETIC) + (13 * EPOCH_SIZE_REAL) + (13 * EPOCH_SIZE_WEAK),
        'description': 'Sequential: Synth ONLY → Real ONLY → Weak ONLY',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0},
            {'stage': 2, 'real': REAL_DATASET_SIZE, 'synthetic': 0, 'weak': 0},
            {'stage': 3, 'real': 0, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE}
        ],
        'hypothesis': 'Pretrain → finetune → robustness (DL pipeline)'
    },

    'C3-Sep': {
        'name': 'C3_Weak→Synth→Real_Sequential',
        'stage_epochs': [13, 13, 13],  # 13×78K + 13×100K + 13×50.6K = 2.973M
        'total_sample_budget': (13 * EPOCH_SIZE_WEAK) + (13 * EPOCH_SIZE_SYNTHETIC) + (13 * EPOCH_SIZE_REAL),
        'description': 'Sequential: Weak ONLY → Synth ONLY → Real ONLY',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE},
            {'stage': 2, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0},
            {'stage': 3, 'real': REAL_DATASET_SIZE, 'synthetic': 0, 'weak': 0}
        ],
        'hypothesis': 'Noisy → clean progression (pure quality-based curriculum)'
    },

    'C4-Sep': {
        'name': 'C4_Synth→Weak→Real_Sequential',
        'stage_epochs': [13, 13, 13],  # 13×100K + 13×78K + 13×50.6K = 2.973M
        'total_sample_budget': (13 * EPOCH_SIZE_SYNTHETIC) + (13 * EPOCH_SIZE_WEAK) + (13 * EPOCH_SIZE_REAL),
        'description': 'Sequential: Synth ONLY → Weak ONLY → Real ONLY',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': SYNTHETIC_DATASET_SIZE, 'weak': 0},
            {'stage': 2, 'real': 0, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE},
            {'stage': 3, 'real': REAL_DATASET_SIZE, 'synthetic': 0, 'weak': 0}
        ],
        'hypothesis': 'Feature learning → noise robustness → clean finetuning'
    },

    # ========================================================================
    # GROUP 6: N2 (CLIP WEAK) EXPERIMENTS
    # Question: How do CLIP weak labels compare to random weak labels?
    # ========================================================================

    'B3-N2': {
        'name': 'B3_Weak_only_CLIP',
        'stage_epochs': [38],  # 38 × 78K = 2.964M (same budget as B3)
        'total_sample_budget': 38 * WEAK_DATASET_SIZE,
        'description': 'Weak-only with N2 (CLIP) labels - tests class disappearance',
        'data_sources': [
            {'stage': 1, 'real': 0, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE, 'weak_type': 'N2'}
        ],
        'hypothesis': 'Can model learn classes with 0% CLIP accuracy? (e.g., redbone: 0/784)'
    },

    'B5-N2': {
        'name': 'B5_Real+Weak_CLIP',
        'stage_epochs': [23],  # 23 × 128.6K = 2.958M (same budget as B5)
        'total_sample_budget': 23 * EPOCH_SIZE_REAL_WEAK,
        'description': 'Real + Weak (CLIP) - does real data help with poor CLIP classes?',
        'data_sources': [
            {'stage': 1, 'real': REAL_DATASET_SIZE, 'synthetic': 0, 'weak': WEAK_DATASET_SIZE, 'weak_type': 'N2'}
        ],
        'hypothesis': 'Real data compensates for CLIP weak label failures'
    },

    'B1-all': {
        'name': 'B1_all_real',
        'stage_epochs': [23],  # 23 × 128.6K = 2.958M (same budget as other strategies)
        'total_sample_budget': 23 * FULL_REAL_DATASET_SIZE,
        'description': 'All real data (no split) - fair diversity comparison to B5',
        'data_sources': [
            {'stage': 1, 'real': FULL_REAL_DATASET_SIZE, 'synthetic': 0, 'weak': 0}
        ],
        'use_full_real': True,  # Flag to use full dataset before split
        'hypothesis': 'Does dataset diversity (128K unique) beat repetition (50K repeated)?'
    },
}


if __name__ == '__main__':
    print("="*80)
    print("COMPREHENSIVE CURRICULUM LEARNING EXPERIMENTAL DESIGN")
    print("="*80)
    print(f"\nDataset Sizes:")
    print(f"  Real (Clean):     {REAL_DATASET_SIZE:,}")
    print(f"  Synthetic (S1):   {SYNTHETIC_DATASET_SIZE:,} (5 diverse styles)")
    print(f"  Weak (N1):        {WEAK_DATASET_SIZE:,} (25% random noise)")

    print(f"\n{'Strategy':<20} {'Epochs':<25} {'Total Samples':<15} {'Description'}")
    print("-"*80)

    # Group by experiment
    baselines_single = ['B1', 'B2', 'B3']
    baselines_two = ['B4', 'B5', 'B6']
    baselines_all = ['B7']
    curriculum_add = ['C1-Add', 'C2-Add', 'C3-Add', 'C4-Add']
    curriculum_sep = ['C1-Sep', 'C2-Sep', 'C3-Sep', 'C4-Sep']

    for group_name, strategies in [
        ("Single Source", baselines_single),
        ("Two Sources", baselines_two),
        ("All Mixed", baselines_all),
        ("Curriculum (Add)", curriculum_add),
        ("Curriculum (Sep)", curriculum_sep)
    ]:
        print(f"\n{group_name}:")
        for name in strategies:
            cfg = STRATEGY_CONFIGS[name]
            epochs = str(cfg['stage_epochs'])
            budget = f"{cfg['total_sample_budget']:,}"
            desc = cfg['description'][:50]
            print(f"  {name:<18} {epochs:<23} {budget:<15} {desc}")

    print("\n" + "="*80)
    print("Total: 15 strategies (7 baselines + 8 curriculum)")
    print("Fair comparison: All strategies see ~3.0M samples")
    print("="*80)
