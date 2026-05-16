import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.lines as mlines
import numpy as np

# Create figure
fig, ax = plt.subplots(1, 1, figsize=(16, 12))
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis('off')

# Define colors
color_data = '#E8F4F8'
color_process = '#FFF4E6'
color_model = '#F0E6FF'
color_output = '#E6F7E6'
color_border = '#333333'

# Title
ax.text(5, 11.5, 'GPU RUNTIME PREDICTION SYSTEM - ARCHITECTURAL DIAGRAM', 
        fontsize=16, fontweight='bold', ha='center', 
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#CCCCCC', edgecolor='black', linewidth=2))

# ==================== LAYER 1: DATA INPUT ====================
ax.text(0.5, 10.8, 'LAYER 1: DATA ACQUISITION', fontsize=11, fontweight='bold', style='italic')

# Data Input Boxes
data_boxes = [
    (0.5, 9.5, 1.5, 'Benchmark\nDatasets'),
    (2.3, 9.5, 1.5, 'Operation\nProfiles'),
    (4.1, 9.5, 1.5, 'GPU\nSpecifications'),
    (5.9, 9.5, 1.5, 'Hardware\nMetrics'),
    (7.7, 9.5, 1.5, 'Training\nData'),
]

for x, y, width, label in data_boxes:
    fancy_box = FancyBboxPatch((x, y), width, 1.2, boxstyle="round,pad=0.05", 
                               edgecolor=color_border, facecolor=color_data, linewidth=1.5)
    ax.add_patch(fancy_box)
    ax.text(x + width/2, y + 0.6, label, fontsize=9, ha='center', va='center', fontweight='bold')

# ==================== LAYER 2: DATA PREPROCESSING ====================
ax.text(0.5, 8.8, 'LAYER 2: DATA PREPROCESSING', fontsize=11, fontweight='bold', style='italic')

preprocess_boxes = [
    (0.8, 7.5, 2, 'Data\nAggregation'),
    (3.2, 7.5, 2, 'Feature\nEngineering'),
    (5.6, 7.5, 2, 'Normalization &\nCleaning'),
]

for x, y, width, label in preprocess_boxes:
    fancy_box = FancyBboxPatch((x, y), width, 1, boxstyle="round,pad=0.05", 
                               edgecolor=color_border, facecolor=color_process, linewidth=1.5)
    ax.add_patch(fancy_box)
    ax.text(x + width/2, y + 0.5, label, fontsize=9, ha='center', va='center', fontweight='bold')

# Arrow from Layer 1 to Layer 2
arrow1 = FancyArrowPatch((5, 9.5), (5, 8.5), arrowstyle='->', mutation_scale=25, 
                        linewidth=2, color='#333333')
ax.add_patch(arrow1)

# ==================== LAYER 3: MODEL TRAINING ====================
ax.text(0.5, 7.2, 'LAYER 3: MODEL TRAINING & ENSEMBLE', fontsize=11, fontweight='bold', style='italic')

# Train/Test Split
train_box = FancyBboxPatch((0.5, 5.8), 1.8, 0.8, boxstyle="round,pad=0.05", 
                          edgecolor=color_border, facecolor=color_process, linewidth=1.5)
ax.add_patch(train_box)
ax.text(1.4, 6.2, 'Train/Test\nSplit\n(80/20)', fontsize=8, ha='center', va='center', fontweight='bold')

# MLP Model
mlp_box = FancyBboxPatch((2.8, 5.8), 1.8, 0.8, boxstyle="round,pad=0.05", 
                        edgecolor=color_border, facecolor=color_model, linewidth=1.5)
ax.add_patch(mlp_box)
ax.text(3.7, 6.2, 'MLP\nRegressor\n(3 Layers)', fontsize=8, ha='center', va='center', fontweight='bold')

# Wave Scaling Model
wave_box = FancyBboxPatch((5.1, 5.8), 1.8, 0.8, boxstyle="round,pad=0.05", 
                         edgecolor=color_border, facecolor=color_model, linewidth=1.5)
ax.add_patch(wave_box)
ax.text(6, 6.2, 'Wave Scaling\n(Roofline)', fontsize=8, ha='center', va='center', fontweight='bold')

# Operation Ensemble
op_box = FancyBboxPatch((7.4, 5.8), 1.8, 0.8, boxstyle="round,pad=0.05", 
                       edgecolor=color_border, facecolor=color_model, linewidth=1.5)
ax.add_patch(op_box)
ax.text(8.3, 6.2, 'Operation\nEnsemble\nRegressor', fontsize=8, ha='center', va='center', fontweight='bold')

# Arrow from preprocessing to training
arrow2 = FancyArrowPatch((5, 7.5), (5, 6.6), arrowstyle='->', mutation_scale=25, 
                        linewidth=2, color='#333333')
ax.add_patch(arrow2)

# ==================== LAYER 4: HYBRID PREDICTOR ====================
ax.text(0.5, 5.5, 'LAYER 4: HYBRID PREDICTION ENGINE', fontsize=11, fontweight='bold', style='italic')

hybrid_box = FancyBboxPatch((2.5, 4.2), 4.5, 1, boxstyle="round,pad=0.05", 
                           edgecolor=color_border, facecolor='#FFE6E6', linewidth=2)
ax.add_patch(hybrid_box)
ax.text(4.75, 4.8, 'HYBRID PREDICTOR', fontsize=10, ha='center', va='center', 
        fontweight='bold', color='#CC0000')
ax.text(4.75, 4.4, 'Ensemble Blend: α·MLP + (1-α)·Wave_Scaling', fontsize=8, 
        ha='center', va='center', style='italic')

# Arrows from models to hybrid
for x_pos in [1.4, 3.7, 6, 8.3]:
    arrow = FancyArrowPatch((x_pos, 5.8), (4.75, 5.2), arrowstyle='->', mutation_scale=20, 
                           linewidth=1.5, color='#666666', linestyle='dashed')
    ax.add_patch(arrow)

# ==================== LAYER 5: EVALUATION ====================
ax.text(0.5, 4, 'LAYER 5: EVALUATION & VALIDATION', fontsize=11, fontweight='bold', style='italic')

eval_boxes = [
    (0.5, 2.6, 2.2, 'GPU-Level\nEvaluation'),
    (2.9, 2.6, 2.2, 'Operation-Level\nAnalysis'),
    (5.3, 2.6, 2.2, 'Cross-GPU\nScaling'),
    (7.7, 2.6, 2.2, 'Performance\nMetrics'),
]

for x, y, width, label in eval_boxes:
    fancy_box = FancyBboxPatch((x, y), width, 1, boxstyle="round,pad=0.05", 
                               edgecolor=color_border, facecolor=color_output, linewidth=1.5)
    ax.add_patch(fancy_box)
    ax.text(x + width/2, y + 0.5, label, fontsize=8, ha='center', va='center', fontweight='bold')

# Arrow from hybrid to evaluation
arrow3 = FancyArrowPatch((4.75, 4.2), (4.75, 3.6), arrowstyle='->', mutation_scale=25, 
                        linewidth=2, color='#333333')
ax.add_patch(arrow3)

# ==================== LAYER 6: RESULTS & VISUALIZATION ====================
ax.text(0.5, 2.3, 'LAYER 6: RESULTS & VISUALIZATION', fontsize=11, fontweight='bold', style='italic')

result_boxes = [
    (1, 0.8, 3.2, 'Performance\nReports &\nTables'),
    (4.4, 0.8, 3.2, 'Statistical\nAnalysis &\nGraphs'),
]

for x, y, width, label in result_boxes:
    fancy_box = FancyBboxPatch((x, y), width, 1.2, boxstyle="round,pad=0.05", 
                               edgecolor=color_border, facecolor='#E6E6FA', linewidth=1.5)
    ax.add_patch(fancy_box)
    ax.text(x + width/2, y + 0.6, label, fontsize=9, ha='center', va='center', fontweight='bold')

# Arrow from evaluation to results
arrow4 = FancyArrowPatch((4.75, 2.6), (4.75, 2), arrowstyle='->', mutation_scale=25, 
                        linewidth=2, color='#333333')
ax.add_patch(arrow4)

# ==================== SIDE PANEL: KEY COMPONENTS ====================
ax.text(9.2, 10.5, 'KEY COMPONENTS', fontsize=10, fontweight='bold', 
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFFFCC', edgecolor='black'))

components_text = '''
• Data Pipeline: 4.1M Records
• Feature Engineering: 20 Features
• MLP: 3-Layer Neural Network
• Wave Scaling: Roofline Model
• Arithmetic Intensity Analysis
• Gamma Calculation (Hard/Smooth)
• Operation-Specific Ensemble
• Hybrid Blending (α = 0.5)
• Cross-GPU Prediction
• Performance Metrics (MAPE, R²)
'''

ax.text(9.2, 7, components_text, fontsize=7, va='top', family='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#F0F0F0', edgecolor='#999999', linewidth=1))

# ==================== BOTTOM LEGEND ====================
legend_y = -0.5
ax.text(0.5, legend_y, 'Data Flow:', fontsize=9, fontweight='bold')
ax.text(2, legend_y, '─→ (Sequential)', fontsize=8, style='italic')
ax.text(4, legend_y, '- - → (Ensemble)', fontsize=8, style='italic')

# Add component boxes legend
legend_colors = [
    (color_data, 'Input Data'),
    (color_process, 'Processing'),
    (color_model, 'Model Training'),
    (color_output, 'Evaluation'),
]

legend_x = 6
for color, label in legend_colors:
    rect = mpatches.Rectangle((legend_x, legend_y - 0.2), 0.3, 0.2, 
                              facecolor=color, edgecolor='black', linewidth=1)
    ax.add_patch(rect)
    ax.text(legend_x + 0.5, legend_y - 0.1, label, fontsize=8, va='center')
    legend_x += 1.2

plt.tight_layout()
plt.savefig('results/figures/10_architecture_diagram_uml.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("✓ Architecture UML Diagram saved: results/figures/10_architecture_diagram_uml.png")
plt.show()
