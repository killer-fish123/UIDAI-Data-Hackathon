"""
Visualization Utilities for Aadhaar Analysis
High-quality visualizations for hackathon submission
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


class AadhaarVisualizer:
    """Create visualizations for Aadhaar analysis"""
    
    def __init__(self, output_dir: str = "./outputs/figures"):
        """Initialize visualizer with output directory"""
        self.output_dir = output_dir
        self.color_palette = sns.color_palette("husl", 8)
    
    def plot_state_comparison(
        self,
        df: pd.DataFrame,
        metric: str,
        title: str,
        top_n: int = 15,
        save_name: Optional[str] = None
    ) -> None:
        """
        Create bar chart comparing states
        
        Args:
            df: DataFrame with state-level data
            metric: Column name to plot
            title: Plot title
            top_n: Number of top states to show
            save_name: Filename to save plot
        """
        state_data = df.groupby('state')[metric].mean().sort_values(ascending=False).head(top_n)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.barh(range(len(state_data)), state_data.values, color=self.color_palette[0])
        ax.set_yticks(range(len(state_data)))
        ax.set_yticklabels(state_data.index)
        ax.set_xlabel(metric.replace('_', ' ').title())
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        # Add value labels
        for i, (idx, val) in enumerate(state_data.items()):
            ax.text(val, i, f' {val:.2f}', va='center')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_age_distribution(
        self,
        df: pd.DataFrame,
        save_name: Optional[str] = None
    ) -> None:
        """
        Plot age group distribution across datasets
        
        Args:
            df: DataFrame with age group columns
            save_name: Filename to save plot
        """
        age_cols = {
            'total_enrol_0_5': '0-5 Years (Enrolment)',
            'total_enrol_5_17': '5-17 Years (Enrolment)',
            'total_enrol_18_plus': '18+ Years (Enrolment)',
            'total_demo_5_17': '5-17 Years (Demographic)',
            'total_bio_5_17': '5-17 Years (Biometric)'
        }
        
        available_cols = [col for col in age_cols.keys() if col in df.columns]
        
        data = []
        for col in available_cols:
            data.append({
                'Category': age_cols[col],
                'Count': df[col].sum()
            })
        
        plot_df = pd.DataFrame(data)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(range(len(plot_df)), plot_df['Count'], color=self.color_palette[:len(plot_df)])
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(plot_df['Category'], rotation=45, ha='right')
        ax.set_ylabel('Total Count (Millions)')
        ax.set_title('Age Group Distribution Across Activities', fontsize=14, fontweight='bold')
        
        # Format y-axis in millions
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
        
        # Add value labels
        for i, val in enumerate(plot_df['Count']):
            ax.text(i, val, f'{val/1e6:.1f}M', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_update_rates_comparison(
        self,
        df: pd.DataFrame,
        save_name: Optional[str] = None
    ) -> None:
        """
        Compare update rates between children and adults
        
        Args:
            df: DataFrame with update rate columns
            save_name: Filename to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Child update rates
        child_data = df[df['child_combined_update_rate'] > 0]['child_combined_update_rate']
        axes[0].hist(child_data, bins=50, color=self.color_palette[1], alpha=0.7, edgecolor='black')
        axes[0].axvline(child_data.mean(), color='red', linestyle='--', label=f'Mean: {child_data.mean():.2f}')
        axes[0].axvline(child_data.median(), color='orange', linestyle='--', label=f'Median: {child_data.median():.2f}')
        axes[0].set_xlabel('Update Rate')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Children (5-17) Update Rate Distribution', fontweight='bold')
        axes[0].legend()
        
        # Adult update rates
        adult_data = df[df['adult_combined_update_rate'] > 0]['adult_combined_update_rate']
        axes[1].hist(adult_data, bins=50, color=self.color_palette[2], alpha=0.7, edgecolor='black')
        axes[1].axvline(adult_data.mean(), color='red', linestyle='--', label=f'Mean: {adult_data.mean():.2f}')
        axes[1].axvline(adult_data.median(), color='orange', linestyle='--', label=f'Median: {adult_data.median():.2f}')
        axes[1].set_xlabel('Update Rate')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Adults (18+) Update Rate Distribution', fontweight='bold')
        axes[1].legend()
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_risk_distribution(
        self,
        df: pd.DataFrame,
        risk_score_col: str = 'risk_score',
        save_name: Optional[str] = None
    ) -> None:
        """
        Plot risk score distribution
        
        Args:
            df: DataFrame with risk scores
            risk_score_col: Name of risk score column
            save_name: Filename to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Distribution
        axes[0].hist(df[risk_score_col], bins=50, color=self.color_palette[3], alpha=0.7, edgecolor='black')
        axes[0].axvline(df[risk_score_col].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df[risk_score_col].mean():.1f}')
        axes[0].set_xlabel('Risk Score')
        axes[0].set_ylabel('Number of Pincodes')
        axes[0].set_title('Risk Score Distribution', fontweight='bold')
        axes[0].legend()
        
        # Risk categories
        risk_categories = pd.cut(
            df[risk_score_col],
            bins=[0, 30, 50, 70, 100],
            labels=['Low', 'Medium', 'High', 'Critical']
        )
        risk_counts = risk_categories.value_counts()
        
        colors = ['green', 'yellow', 'orange', 'red']
        axes[1].pie(
            risk_counts.values,
            labels=risk_counts.index,
            autopct='%1.1f%%',
            colors=colors,
            startangle=90
        )
        axes[1].set_title('Risk Category Distribution', fontweight='bold')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_correlation_heatmap(
        self,
        df: pd.DataFrame,
        features: List[str],
        save_name: Optional[str] = None
    ) -> None:
        """
        Plot correlation heatmap for features
        
        Args:
            df: DataFrame with features
            features: List of feature columns to include
            save_name: Filename to save plot
        """
        available_features = [f for f in features if f in df.columns]
        corr_matrix = df[available_features].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=1,
            cbar_kws={'shrink': 0.8},
            ax=ax
        )
        ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_time_series(
        self,
        df: pd.DataFrame,
        date_col: str,
        value_col: str,
        group_col: Optional[str] = None,
        title: str = "Time Series",
        save_name: Optional[str] = None
    ) -> None:
        """
        Plot time series data
        
        Args:
            df: DataFrame with time series data
            date_col: Date column name
            value_col: Value column name
            group_col: Optional grouping column
            title: Plot title
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(14, 6))
        
        if group_col and group_col in df.columns:
            for i, (name, group) in enumerate(df.groupby(group_col)):
                group = group.sort_values(date_col)
                ax.plot(
                    group[date_col],
                    group[value_col],
                    label=name,
                    color=self.color_palette[i % len(self.color_palette)],
                    linewidth=2
                )
        else:
            df_sorted = df.sort_values(date_col)
            ax.plot(df_sorted[date_col], df_sorted[value_col], color=self.color_palette[0], linewidth=2)
        
        ax.set_xlabel('Date')
        ax.set_ylabel(value_col.replace('_', ' ').title())
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        if group_col:
            ax.legend()
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f"{self.output_dir}/{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_interactive_map(
        self,
        df: pd.DataFrame,
        color_col: str,
        title: str,
        save_name: Optional[str] = None
    ) -> go.Figure:
        """
        Create interactive choropleth map (placeholder - requires geojson)
        
        Args:
            df: DataFrame with state/district data
            color_col: Column to use for coloring
            title: Map title
            save_name: Filename to save HTML
            
        Returns:
            Plotly figure object
        """
        state_data = df.groupby('state')[color_col].mean().reset_index()
        
        fig = px.bar(
            state_data.sort_values(color_col, ascending=False).head(20),
            x=color_col,
            y='state',
            orientation='h',
            title=title,
            labels={color_col: color_col.replace('_', ' ').title()},
            color=color_col,
            color_continuous_scale='RdYlGn_r'
        )
        
        fig.update_layout(height=600, showlegend=False)
        
        if save_name:
            fig.write_html(f"{self.output_dir}/{save_name}")
        
        return fig


def create_executive_summary_plot(
    high_risk_count: int,
    affected_population: int,
    top_states: List[str],
    save_path: str
) -> None:
    """
    Create executive summary infographic
    
    Args:
        high_risk_count: Number of high-risk pincodes
        affected_population: Estimated affected population
        top_states: List of top affected states
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.4)
    
    # Main headline
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.text(
        0.5, 0.5,
        "India's Digital Divide\nChildren at Risk of Aadhaar Exclusion",
        ha='center', va='center',
        fontsize=24, fontweight='bold',
        color='#d62728'
    )
    ax_main.axis('off')
    
    # Key metrics
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.text(0.5, 0.7, f"{high_risk_count:,}", ha='center', va='center', 
            fontsize=32, fontweight='bold', color='#ff7f0e')
    ax1.text(0.5, 0.3, "High-Risk\nPincodes", ha='center', va='center', fontsize=14)
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.text(0.5, 0.7, f"{affected_population/1e6:.1f}M", ha='center', va='center',
            fontsize=32, fontweight='bold', color='#d62728')
    ax2.text(0.5, 0.3, "Children\nAt Risk", ha='center', va='center', fontsize=14)
    ax2.axis('off')
    
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.text(0.5, 0.7, f"{len(top_states)}", ha='center', va='center',
            fontsize=32, fontweight='bold', color='#9467bd')
    ax3.text(0.5, 0.3, "Priority\nStates", ha='center', va='center', fontsize=14)
    ax3.axis('off')
    
    # Top states list
    ax_states = fig.add_subplot(gs[2, :])
    ax_states.text(0.5, 0.9, "Top Priority States", ha='center', va='top',
                  fontsize=16, fontweight='bold')
    state_text = " • ".join(top_states[:5])
    ax_states.text(0.5, 0.5, state_text, ha='center', va='center', fontsize=12)
    ax_states.axis('off')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


if __name__ == "__main__":
    print("Visualization module loaded successfully")
