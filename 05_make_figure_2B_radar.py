# -*- coding: utf-8 -*-
"""Figure 2B: radar plots of the mean presence rate of dominant taxa.

Mean presence rate = proportion of one-minute recordings of the annotated day
containing vocalizations, for dominant taxa during day and night, in each of the
five habitats. One radar plot is produced per habitat x period.

Usage (from the repository root):
    python scripts/05_make_figure_2B_radar.py
Input : presence_rate_acoustic_data.xlsx (Zenodo)
Output: radar_<habitat>_<period>.png (10 files; Lagoon is written as Pond)
Independent of stages 1-4. The aggregated sheets are checked against the raw
annotation sheets before plotting.
"""
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================

# Relative paths are resolved from the repository root.
INPUT_FILE = "data/presence_rate_acoustic_data.xlsx"
OUTPUT_DIR = "data/figures_RF_V2/Figure2B_radar"
REPO_ROOT = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
INPUT_FILE = Path(INPUT_FILE) if Path(INPUT_FILE).is_absolute() else REPO_ROOT / INPUT_FILE
OUTPUT_DIR = Path(OUTPUT_DIR) if Path(OUTPUT_DIR).is_absolute() else REPO_ROOT / OUTPUT_DIR

# Internal habitat label -> label used in the article (file names only)
LOCATION_LABELS = {"Lagoon": "Pond"}

# Month order
MONTH_ORDER = ["March", "May", "July", "October", "December"]
MONTH_SHORT = ["Mar", "May", "Jul", "Oct", "Dec"]

# Color palettes
PALETTE_DAY = {
    "Amphibians (audible)": "#6A706E",
    "Birds (audible)": "#B4B3E3",
    "Insects (audible)": "#361354",
    "Insects (ultrasonic)": "#E54B4B"
}

PALETTE_NIGHT = {
    "Amphibians (audible)": "#6A706E",
    "Birds (audible)": "#B4B3E3",
    "Insects (audible)": "#361354",
    "Bats (ultrasonic)": "#E29578",
    "Insects (ultrasonic)": "#E54B4B"
}

# Radar angles: calendar position of each month on a 12-month circle, 30 degrees
# per month (Mar = 60, May = 120, Jul = 180, Oct = 270, Dec = 330 degrees).
# The last value repeats the first one to close the polygon.
ANGLES = [1.0472, 2.0944, 3.14159, 4.71239, 5.75959, 1.0472]

# ============================================================================
# PROCESSING FUNCTIONS
# ============================================================================

def load_consolidated_data(filepath):
    """Loads and prepares consolidated data"""
    df_audible = pd.read_excel(filepath, sheet_name='Audible_Aggregated')
    df_ultrason = pd.read_excel(filepath, sheet_name='Ultrasonic_Aggregated')
    
    # Restructure to format expected by radar plot
    data = []
    
    # Audible data
    for _, row in df_audible.iterrows():
        data.append({
            'Location': row['Location'],
            'Month': row['Month'],
            'Period': row['Period'],
            'Source': 'Birds (audible)',
            'Presence_rate': row['Bird_rate']
        })
        data.append({
            'Location': row['Location'],
            'Month': row['Month'],
            'Period': row['Period'],
            'Source': 'Insects (audible)',
            'Presence_rate': row['Insect_rate']
        })
        data.append({
            'Location': row['Location'],
            'Month': row['Month'],
            'Period': row['Period'],
            'Source': 'Amphibians (audible)',
            'Presence_rate': row['Amphibian_rate']
        })
    
    # Ultrasonic data
    for _, row in df_ultrason.iterrows():
        data.append({
            'Location': row['Location'],
            'Month': row['Month'],
            'Period': row['Period'],
            'Source': 'Bats (ultrasonic)',
            'Presence_rate': row['Bat_rate']
        })
        data.append({
            'Location': row['Location'],
            'Month': row['Month'],
            'Period': row['Period'],
            'Source': 'Insects (ultrasonic)',
            'Presence_rate': row['Insect_rate']
        })
    
    return pd.DataFrame(data)


def check_aggregation(filepath, tol=1e-9):
    """Check that the aggregated rates equal the mean of the raw annotations."""
    for raw, agg, pairs in [
            ('Audible_Raw', 'Audible_Aggregated',
             {'Bird': 'Bird_rate', 'Insect': 'Insect_rate', 'Amphibian': 'Amphibian_rate'}),
            ('Ultrasonic_Raw', 'Ultrasonic_Aggregated',
             {'Bat': 'Bat_rate', 'Insect': 'Insect_rate'})]:
        keys = ['Location', 'Month', 'Period']
        mean = pd.read_excel(filepath, sheet_name=raw).groupby(keys)[list(pairs)].mean()
        table = pd.read_excel(filepath, sheet_name=agg).set_index(keys)
        for taxon, rate in pairs.items():
            if (mean[taxon] - table[rate].reindex(mean.index)).abs().max() > tol:
                raise ValueError(f'{agg}.{rate} does not match {raw}.{taxon}')
    print('Aggregated rates match the raw annotations.')


def create_radar_plot(df_all, location, period):
    """Creates a radar plot for a given location and period"""
    df_plot = df_all[(df_all["Location"] == location) & (df_all["Period"] == period)]
    
    # Filter sources (no bats during day)
    sources = df_plot["Source"].unique()
    if period == "day":
        sources = [s for s in sources if s != "Bats (ultrasonic)"]
    
    palette = PALETTE_DAY if period == "day" else PALETTE_NIGHT
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    # Plot each source
    for source in sources:
        values = df_plot[df_plot["Source"] == source].set_index("Month").reindex(MONTH_ORDER)["Presence_rate"].fillna(0).values
        values = np.concatenate((values, [values[0]]))  # Close polygon
        
        ax.plot(ANGLES, values, label=source, color=palette.get(source, "grey"), 
                linewidth=1, marker='o', markersize=3)
        ax.fill(ANGLES, values, alpha=0.4, color=palette.get(source, "grey"))
    
    # Visual configuration
    ax.set_theta_direction(-1)
    ax.set_theta_offset(np.pi / 2)
    ax.set_xticks(ANGLES[:-1])
    ax.set_xticklabels(MONTH_SHORT, fontsize=32, fontweight='bold')
    ax.tick_params(axis='x', pad=20)
    
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_yticklabels([f"{x:.1f}" for x in np.linspace(0, 1, 6)])
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))
    
    plt.tight_layout()
    return fig


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("Loading consolidated data...")
    check_aggregation(INPUT_FILE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all = load_consolidated_data(INPUT_FILE)
    
    locations = df_all["Location"].unique()
    periods = df_all["Period"].unique()
    
    print(f"Available locations: {', '.join(locations)}")
    print(f"Available periods: {', '.join(periods)}")
    print("\nGenerating radar plots...")
    
    # Generate all plots
    for location in locations:
        for period in periods:
            print(f"  - {location} ({period})")
            fig = create_radar_plot(df_all, location, period)
            
            # Save
            filename = OUTPUT_DIR / f"radar_{LOCATION_LABELS.get(location, location)}_{period}.png"
            fig.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"    Saved: {filename}")
    
    print("\n✓ All plots have been generated!")


# ============================================================================
# FUNCTION FOR SINGLE PLOT
# ============================================================================

def plot_single_radar(location="Lagoon", period="night"):
    """
    Generates a single radar plot (simplified interface)
    
    Args:
        location: "Wetgrassland", "Savannah", "Forest", "Lake", "Lagoon"
        period: "day" or "night"
    """
    print(f"Generating radar for {location} ({period})...")
    df_all = load_consolidated_data(INPUT_FILE)
    fig = create_radar_plot(df_all, location, period)
    plt.show()


if __name__ == "__main__":
    # Option 1: generate all plots and save them (default)
    main()
    
    # Option 2: display a single interactive plot
    # plot_single_radar(location="Lagoon", period="night")