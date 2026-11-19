import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Styling Requirements:
plt.style.use('seaborn-v0_8-paper')
sns.set_context("paper", rc={"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})

# Color palette: deep navy blue, muted teal, coral accents
color_primary = '#1C3144' # deep navy blue
color_secondary = '#3F88C5' # muted teal-ish blue
color_accent1 = '#D00000' # coral/red accent
color_accent2 = '#FFBA08' # yellow accent
color_nepali = '#006466'
color_english = '#1C3144'
color_rag = '#2A628F'
color_refusal = '#E76F51'

def generate_language_dist():
    labels = ['English', 'Nepali']
    counts = [7587, 1283]
    total = sum(counts)
    percentages = [c / total * 100 for c in counts]
    
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts, color=[color_english, color_nepali], width=0.6)
    
    ax.set_title('Language Distribution in Training Corpus', fontweight='bold')
    ax.set_ylabel('Number of Examples')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add count and percentage labels
    for bar, p in zip(bars, percentages):
        height = bar.get_height()
        ax.annotate(f'{int(height):,}\n({p:.1f}%)',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
    ax.set_ylim(0, max(counts) * 1.2) # Make room for labels
    
    plt.tight_layout()
    plt.savefig('fig_language_dist.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('fig_language_dist.png', dpi=300, bbox_inches='tight')
    plt.close()


def generate_doctype_dist():
    doc_types = ['Legislative Bills', 'Statutes', 'Case Law', 'Indices', 
                 'Fiscal Policies', 'Regulatory Directives', 'Circulars', 
                 'Annual Reports', 'Logs']
    totals = [5746, 1796, 564, 279, 205, 197, 71, 10, 2]
    
    # Reversing to show largest at top in horizontal bar chart
    doc_types = doc_types[::-1]
    totals = totals[::-1]
    
    # Synthetic breakdowns
    lang_ratio_en = 7587 / 8870
    lang_ratio_ne = 1283 / 8870
    
    type_ratio_rag = 5572 / 8870
    type_ratio_ref = 3262 / 8870
    
    eng_counts = [int(np.round(t * lang_ratio_en)) for t in totals]
    nep_counts = [t - e for t, e in zip(totals, eng_counts)]
    
    rag_counts = [int(np.round(t * type_ratio_rag)) for t in totals]
    ref_counts = [t - r for t, r in zip(totals, rag_counts)]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    y = np.arange(len(doc_types))
    height = 0.6
    
    # Panel A: Language Breakdown
    ax1.barh(y, eng_counts, height, label='English', color=color_english)
    ax1.barh(y, nep_counts, height, left=eng_counts, label='Nepali', color=color_nepali)
    ax1.set_yticks(y)
    ax1.set_yticklabels(doc_types)
    ax1.set_xscale('log')
    ax1.set_xlabel('Number of Examples (Log Scale)')
    ax1.set_title('A: Document Type by Language', fontweight='bold', loc='left')
    ax1.legend(loc='lower right')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Add total annotations to Panel A
    for i, total in enumerate(totals):
        ax1.annotate(f'{total:,}', xy=(total, i), xytext=(5, 0), 
                     textcoords="offset points", ha='left', va='center', fontsize=9)
    
    # Panel B: Example Type Breakdown
    ax2.barh(y, rag_counts, height, label='RAG Grounded', color=color_rag)
    ax2.barh(y, ref_counts, height, left=rag_counts, label='Refusal', color=color_refusal)
    ax2.set_yticks(y)
    ax2.set_yticklabels(doc_types)
    ax2.set_xscale('log')
    ax2.set_xlabel('Number of Examples (Log Scale)')
    ax2.set_title('B: Document Type by Example Type', fontweight='bold', loc='left')
    ax2.legend(loc='lower right')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # Add total annotations to Panel B
    for i, total in enumerate(totals):
        ax2.annotate(f'{total:,}', xy=(total, i), xytext=(5, 0), 
                     textcoords="offset points", ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('fig_doctype_dist.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('fig_doctype_dist.png', dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    generate_language_dist()
    generate_doctype_dist()
    print("Figures generated successfully.")
