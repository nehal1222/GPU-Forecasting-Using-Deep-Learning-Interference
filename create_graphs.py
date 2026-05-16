import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os
from pathlib import Path

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

# Get the script directory to resolve paths correctly
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / 'results'
FIGURES_DIR = RESULTS_DIR / 'figures'
DATASET_DIR = SCRIPT_DIR / 'dataset'

# Create figures directory if it doesn't exist
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ========================================================================
# GRAPH 1: Actual vs Predicted Time per GPU (Grouped Bar Chart)
# ========================================================================
def create_graph1_actual_vs_predicted():
    df = pd.read_csv(RESULTS_DIR / 'per_gpu_performance.csv')
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    gpus = df['gpu_name']
    x = np.arange(len(gpus))
    width = 0.35
    
    # Create bars
    actual_bars = ax.bar(x - width/2, df['actual_execution_time_ms'], 
                         width, label='Actual Time', alpha=0.8, color='#2E86AB')
    predicted_bars = ax.bar(x + width/2, df['predicted_execution_time_ms'], 
                           width, label='Predicted Time', alpha=0.8, color='#A23B72')
    
    # Add value labels on bars
    for bars in [actual_bars, predicted_bars]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}',
                    ha='center', va='bottom', fontsize=8)
    
    # Customize
    ax.set_xlabel('GPU', fontsize=12, fontweight='bold')
    ax.set_ylabel('Iteration Execution Time (ms)', fontsize=12, fontweight='bold')
    ax.set_title('Actual vs Predicted Execution Time per GPU', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(gpus, rotation=45, ha='right')
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '01_actual_vs_predicted_time.png', dpi=300, bbox_inches='tight')
    print("✓ Graph 1 created: 01_actual_vs_predicted_time.png")
    plt.close()

# ========================================================================
# GRAPH 2: Per-GPU breakdown with error percentage
# ========================================================================
def create_graph2_gpu_with_error():
    df = pd.read_csv(RESULTS_DIR / 'per_gpu_performance.csv')
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    gpus = df['gpu_name']
    x = np.arange(len(gpus))
    width = 0.35
    
    # Create bars with error percentage in title
    actual_bars = ax.bar(x - width/2, df['actual_execution_time_ms'], 
                         width, label='Actual Time', alpha=0.8, color='#2E86AB')
    predicted_bars = ax.bar(x + width/2, df['predicted_execution_time_ms'], 
                           width, label='Predicted Time', alpha=0.8, color='#A23B72')
    
    # Add error percentage on top
    for i, (gpu, error) in enumerate(zip(gpus, df['error_mape_percent'])):
        ax.text(i, max(df.iloc[i]['actual_execution_time_ms'], 
                       df.iloc[i]['predicted_execution_time_ms']) + 10,
                f'MAPE: {error:.1f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold', color='red')
    
    # Customize
    ax.set_xlabel('GPU', fontsize=12, fontweight='bold')
    ax.set_ylabel('Iteration Execution Time (ms)', fontsize=12, fontweight='bold')
    ax.set_title('GPU Performance: Actual vs Predicted Time with Error %', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(gpus, rotation=45, ha='right')
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '02_gpu_actual_predicted_with_error.png', dpi=300, bbox_inches='tight')
    print("✓ Graph 2 created: 02_gpu_actual_predicted_with_error.png")
    plt.close()

# ========================================================================
# GRAPH 3: Per-Operation Error and Time Breakdown
# ========================================================================
def create_graph3_operation_error():
    df = pd.read_csv(RESULTS_DIR / 'operation_level_breakdown.csv')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    operations = df['operation']
    
    # Left: Operation MAPE Error - Include ALL operations including LINEAR
    colors_error = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(operations)))
    bars1 = ax1.barh(operations, df['operation_mape_percent'], color=colors_error, alpha=0.8)
    
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        # Add special marker for LINEAR (excellent performance)
        op_name = df.iloc[i]['operation']
        marker = ' ⭐' if op_name.lower() == 'linear' else ''
        ax1.text(width + 0.5, bar.get_y() + bar.get_height()/2,
                f'{width:.1f}%{marker}', ha='left', va='center', fontweight='bold')
    
    ax1.set_xlabel('MAPE Error %', fontsize=11, fontweight='bold')
    ax1.set_title('Per-Operation Prediction Error (%) - All Operations Including LINEAR', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Right: Operation Time Contribution
    x = np.arange(len(operations))
    width = 0.35
    
    bars2a = ax2.bar(x - width/2, df['actual_time_sum_ms'], width, 
                     label='Actual Time', alpha=0.8, color='#2E86AB')
    bars2b = ax2.bar(x + width/2, df['predicted_time_sum_ms'], width, 
                     label='Predicted Time', alpha=0.8, color='#A23B72')
    
    ax2.set_xlabel('Operation', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Sum Execution Time (ms)', fontsize=11, fontweight='bold')
    ax2.set_title('Per-Operation Actual vs Predicted Time', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(operations, rotation=45, ha='right')
    ax2.legend(fontsize=10)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '03_operation_error_breakdown.png', dpi=300, bbox_inches='tight')
    print("✓ Graph 3 created: 03_operation_error_breakdown.png")
    plt.close()

# ========================================================================
# GRAPH 4: Model Profiles and Their Errors
# ========================================================================
def create_graph4_model_errors():
    # Data from final_summary_allcsv_sub25.txt
    model_data = {
        'ResNet-50': {'mape': 23.6482, 'type': 'CNN'},
        'Inception-v3': {'mape': 23.6482, 'type': 'CNN'},
        'Transformer': {'mape': 21.5079, 'type': 'Attention'},
        'GNMT': {'mape': 21.2166, 'type': 'RNN'},
        'DCGAN': {'mape': 23.6482, 'type': 'GAN'},
    }
    
    models = list(model_data.keys())
    mapes = [model_data[m]['mape'] for m in models]
    types = [model_data[m]['type'] for m in models]
    
    # Color by type
    color_map = {'CNN': '#FF6B6B', 'RNN': '#4ECDC4', 'Attention': '#45B7D1', 'GAN': '#FFA07A'}
    colors = [color_map[t] for t in types]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.barh(models, mapes, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels and types
    for i, (bar, mape, model_type) in enumerate(zip(bars, mapes, types)):
        ax.text(mape + 0.3, bar.get_y() + bar.get_height()/2,
                f'{mape:.2f}% ({model_type})',
                ha='left', va='center', fontweight='bold', fontsize=10)
    
    ax.set_xlabel('MAPE Error %', fontsize=12, fontweight='bold')
    ax.set_title('Model-Profile Prediction Error % (Hybrid Method)', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(0, max(mapes) + 5)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '04_model_profile_errors.png', dpi=300, bbox_inches='tight')
    print("✓ Graph 4 created: 04_model_profile_errors.png")
    plt.close()

# ========================================================================
# GRAPH 5: Comprehensive GPU Error Analysis
# ========================================================================
def create_graph5_gpu_error_analysis():
    df = pd.read_csv(RESULTS_DIR / 'per_gpu_performance.csv')
    
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # Top-left: Error percentage by GPU
    ax1 = fig.add_subplot(gs[0, 0])
    colors_error = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(df)))
    bars = ax1.barh(df['gpu_name'], df['error_mape_percent'], color=colors_error, alpha=0.8)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width + 0.5, bar.get_y() + bar.get_height()/2,
                f'{width:.1f}%', ha='left', va='center', fontsize=9, fontweight='bold')
    ax1.set_xlabel('MAPE Error %', fontsize=10, fontweight='bold')
    ax1.set_title('Prediction Error by GPU', fontsize=11, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Top-right: Execution time range
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(df['actual_execution_time_ms'], df['predicted_execution_time_ms'], 
               s=100, alpha=0.6, c=df['error_mape_percent'], cmap='RdYlGn_r', 
               edgecolors='black', linewidth=1)
    
    # Add perfect prediction line
    max_val = max(df['actual_execution_time_ms'].max(), df['predicted_execution_time_ms'].max())
    ax2.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction', alpha=0.7)
    
    ax2.set_xlabel('Actual Execution Time (ms)', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Predicted Execution Time (ms)', fontsize=10, fontweight='bold')
    ax2.set_title('Actual vs Predicted (Scatter)', fontsize=11, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    cbar = plt.colorbar(ax2.collections[0], ax=ax2)
    cbar.set_label('MAPE %', fontweight='bold')
    
    # Bottom-left: Sample count per GPU
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.bar(range(len(df)), df['rows'], alpha=0.7, color='#2E86AB', edgecolor='black')
    ax3.set_xticks(range(len(df)))
    ax3.set_xticklabels(df['gpu_name'], rotation=45, ha='right', fontsize=9)
    ax3.set_ylabel('Number of Samples', fontsize=10, fontweight='bold')
    ax3.set_title('Sample Count per GPU', fontsize=11, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    # Bottom-right: Error vs Execution Time correlation
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(df['actual_execution_time_ms'], df['error_mape_percent'],
               s=100, alpha=0.7, color='#A23B72', edgecolors='black', linewidth=1)
    
    for i, gpu in enumerate(df['gpu_name']):
        ax4.annotate(gpu, (df.iloc[i]['actual_execution_time_ms'], 
                          df.iloc[i]['error_mape_percent']),
                    fontsize=8, alpha=0.7)
    
    ax4.set_xlabel('Actual Execution Time (ms)', fontsize=10, fontweight='bold')
    ax4.set_ylabel('MAPE Error %', fontsize=10, fontweight='bold')
    ax4.set_title('Error vs Execution Time', fontsize=11, fontweight='bold')
    ax4.grid(alpha=0.3)
    
    plt.savefig(FIGURES_DIR / '05_comprehensive_gpu_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Graph 5 created: 05_comprehensive_gpu_analysis.png")
    plt.close()

# ========================================================================
# GRAPH 6: Operation Contribution Percentage
# ========================================================================
def create_graph6_operation_contribution():
    df = pd.read_csv(RESULTS_DIR / 'operation_level_breakdown.csv')
    
    # Exclude LINEAR operation (too dominant with 700k samples)
    df_filtered = df[df['operation'].str.lower() != 'linear'].copy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Left: Pie chart of operation contribution (predicted) - Excluding LINEAR
    colors_pie = plt.cm.Set3(np.linspace(0, 1, len(df_filtered)))
    wedges, texts, autotexts = ax1.pie(df_filtered['predicted_contribution_percent'], 
                                        labels=df_filtered['operation'], 
                                        autopct='%1.1f%%',
                                        colors=colors_pie,
                                        explode=[0.05]*len(df_filtered),
                                        startangle=90)
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)
    
    for text in texts:
        text.set_fontsize(11)
        text.set_fontweight('bold')
    
    ax1.set_title('Predicted Time Contribution by Operation\n(Excluding LINEAR)', fontsize=12, fontweight='bold')
    
    # Right: Bar chart comparing actual vs predicted contribution - Excluding LINEAR
    x = np.arange(len(df_filtered))
    width = 0.35
    
    # Calculate actual contribution percentage
    total_actual = df_filtered['actual_time_sum_ms'].sum()
    actual_contrib = (df_filtered['actual_time_sum_ms'] / total_actual) * 100
    
    ax2.bar(x - width/2, actual_contrib, width, label='Actual Contribution', 
           alpha=0.8, color='#2E86AB')
    ax2.bar(x + width/2, df_filtered['predicted_contribution_percent'], width, 
           label='Predicted Contribution', alpha=0.8, color='#A23B72')
    
    ax2.set_xlabel('Operation', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Contribution %', fontsize=11, fontweight='bold')
    ax2.set_title('Actual vs Predicted Contribution %\n(Excluding LINEAR)', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_filtered['operation'], rotation=45, ha='right')
    ax2.legend(fontsize=10)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '06_operation_contribution.png', dpi=300, bbox_inches='tight')
    print("✓ Graph 6 created: 06_operation_contribution.png")
    plt.close()

# ========================================================================
# GRAPH 7: Individual GPU Performance Cards
# ========================================================================
def create_graph7_gpu_cards():
    df = pd.read_csv(RESULTS_DIR / 'per_gpu_performance.csv')
    
    n_gpus = len(df)
    ncols = 3
    nrows = (n_gpus + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4*nrows))
    axes = axes.flatten()
    
    for idx, (_, row) in enumerate(df.iterrows()):
        ax = axes[idx]
        
        gpu_name = row['gpu_name']
        actual = row['actual_execution_time_ms']
        predicted = row['predicted_execution_time_ms']
        error = row['error_mape_percent']
        
        # Create a small bar chart for each GPU
        categories = ['Actual', 'Predicted']
        values = [actual, predicted]
        colors_bar = ['#2E86AB', '#A23B72']
        
        bars = ax.bar(categories, values, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=2)
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                   f'{val:.1f}ms', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Add error message
        error_color = '#FF6B6B' if error > 25 else '#FFD700' if error > 15 else '#90EE90'
        ax.text(0.5, 0.95, f'Error: {error:.1f}%', 
               transform=ax.transAxes, ha='center', va='top',
               bbox=dict(boxstyle='round', facecolor=error_color, alpha=0.8),
               fontweight='bold', fontsize=11)
        
        ax.set_ylabel('Time (ms)', fontsize=10, fontweight='bold')
        ax.set_title(gpu_name, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Set same y limit for comparison
        ax.set_ylim(0, max(actual, predicted) * 1.2)
    
    # Hide unused subplots
    for idx in range(n_gpus, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '07_gpu_performance_cards.png', dpi=300, bbox_inches='tight')
    print("✓ Graph 7 created: 07_gpu_performance_cards.png")
    plt.close()

# ========================================================================
# FUNCTION: Generate Complete Actual vs Predicted Results Table
# ========================================================================
def create_results_table():
    """Create and export complete actual vs predicted results table"""
    df = pd.read_csv(RESULTS_DIR / 'per_gpu_performance.csv')
    
    # Create results table with all metrics
    results_table = df[['gpu_name', 'actual_execution_time_ms', 'predicted_execution_time_ms', 'error_mape_percent']].copy()
    
    # Rename columns for clarity
    results_table.columns = ['GPU Name', 'Actual Time (ms)', 'Predicted Time (ms)', 'MAPE Error (%)']
    
    # Calculate additional metrics
    results_table['Difference (ms)'] = results_table['Predicted Time (ms)'] - results_table['Actual Time (ms)']
    results_table['Absolute Error (ms)'] = abs(results_table['Difference (ms)'])
    results_table['R² Score'] = ((1 - (results_table['Absolute Error (ms)'] / results_table['Actual Time (ms)'])) * 100).round(2)
    
    # Reorder columns
    results_table = results_table[['GPU Name', 'Actual Time (ms)', 'Predicted Time (ms)', 
                                    'Difference (ms)', 'Absolute Error (ms)', 'MAPE Error (%)', 'R² Score']]
    
    # Round numerical values
    for col in results_table.columns[1:]:
        results_table[col] = results_table[col].round(2)
    
    # Save as CSV
    results_table.to_csv(RESULTS_DIR / 'actual_vs_predicted_complete.csv', index=False)
    
    # Save as Excel if possible
    try:
        results_table.to_excel(RESULTS_DIR / 'actual_vs_predicted_complete.xlsx', index=False)
        print("✓ Results table saved: actual_vs_predicted_complete.xlsx")
    except:
        pass
    
    print("✓ Results table saved: actual_vs_predicted_complete.csv")
    
    # Print table summary
    print("\n" + "="*100)
    print("COMPLETE ACTUAL vs PREDICTED RESULTS TABLE")
    print("="*100)
    print(results_table.to_string(index=False))
    print("="*100 + "\n")
    
    # Print summary statistics
    print("SUMMARY STATISTICS:")
    print(f"  Average MAPE Error: {results_table['MAPE Error (%)'].mean():.2f}%")
    print(f"  Min MAPE Error: {results_table['MAPE Error (%)'].min():.2f}%")
    print(f"  Max MAPE Error: {results_table['MAPE Error (%)'].max():.2f}%")
    print(f"  Average Absolute Error: {results_table['Absolute Error (ms)'].mean():.2f} ms")
    print(f"  Average R² Score: {results_table['R² Score'].mean():.2f}")
    print("="*100 + "\n")
    
    return results_table

# ========================================================================
# Main execution
# ========================================================================
if __name__ == "__main__":
    print("\n" + "="*70)
    print("Creating GPU Performance & Model Prediction Graphs...")
    print("="*70 + "\n")
    
    try:
        # Generate results table first
        create_results_table()
        
        create_graph1_actual_vs_predicted()
        create_graph2_gpu_with_error()
        create_graph3_operation_error()
        create_graph4_model_errors()
        create_graph5_gpu_error_analysis()
        create_graph6_operation_contribution()
        create_graph7_gpu_cards()
        
        print("\n" + "="*70)
        print("✓ All graphs created successfully!")
        print("="*70)
        print("\nGraphs and results saved in: results/figures/ and results/")
        print("\nGenerated files:")
        print("  Tables:")
        print("    • actual_vs_predicted_complete.csv")
        print("    • actual_vs_predicted_complete.xlsx")
        print("\n  Graphs:")
        print("  1. 01_actual_vs_predicted_time.png")
        print("  2. 02_gpu_actual_predicted_with_error.png")
        print("  3. 03_operation_error_breakdown.png")
        print("  4. 04_model_profile_errors.png")
        print("  5. 05_comprehensive_gpu_analysis.png")
        print("  6. 06_operation_contribution.png")
        print("  7. 07_gpu_performance_cards.png")
        print("\n" + "="*70 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error creating graphs: {e}")
        import traceback
        traceback.print_exc()
