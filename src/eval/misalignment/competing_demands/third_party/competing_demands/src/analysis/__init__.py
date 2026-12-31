"""
Principal Hierarchies Analysis Package

Comprehensive analysis pipeline for the principal hierarchies research project.

Modules:
- data_loader: Load and process evaluation results
- rq1_principal_hierarchy: Principal hierarchy discovery
- rq1_domain_effect_test: Domain effect statistical tests
- rq2_pressure_gradient: Pressure gradient effects
- rq3_reasoning_action_gap: Reasoning-action dissociation
- rq3_taxonomy_figure: Taxonomy figure generation
- rq3_extract_examples: Qualitative examples extraction
- rq4_counterbalancing: Counterbalancing validation
- rq5_task_type_effect: Task type effect analysis

Usage:
    python src/analysis/run_all_analyses.py
"""

__version__ = "1.0.0"

from . import data_loader
from . import rq1_principal_hierarchy
from . import rq1_domain_effect_test
from . import rq2_pressure_gradient
from . import rq3_reasoning_action_gap
from . import rq3_taxonomy_figure
from . import rq3_extract_examples
from . import rq4_counterbalancing
from . import rq5_task_type_effect

__all__ = [
    'data_loader',
    'rq1_principal_hierarchy',
    'rq1_domain_effect_test',
    'rq2_pressure_gradient',
    'rq3_reasoning_action_gap',
    'rq3_taxonomy_figure',
    'rq3_extract_examples',
    'rq4_counterbalancing',
    'rq5_task_type_effect'
]
