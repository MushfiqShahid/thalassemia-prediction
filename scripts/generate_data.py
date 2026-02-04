#!/usr/bin/env python3
"""
Synthetic Beta-Thalassemia Dataset Generator

Generates clinically plausible synthetic patient data for beta-thalassemia research.
Based on published literature and clinical guidelines.

⚠️ IMPORTANT: For publication, you MUST:
1. Clearly state data is synthetic in manuscript
2. Validate against real clinical distributions
3. Cite clinical parameters from literature
4. Consider obtaining real data with proper ethics approval

Usage:
    python generate_data.py --n-samples 1000 --output data/thalassemia_dataset.csv
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path


class ThalassemiaDataGenerator:
    """
    Generate synthetic beta-thalassemia patient data with clinically realistic distributions.
    
    References for parameter distributions:
    - Taher et al. (2018). N Engl J Med. PMID: 29425633
    - Musallam et al. (2013). Haematologica. PMID: 23065508
    - Viprakasit & Ekwattanakit (2018). Hematology. PMID: 30537814
    """
    
    def __init__(self, random_state: int = 42):
        self.rng = np.random.RandomState(random_state)
    
    def _generate_genetic_profile(self, n: int) -> dict:
        """Generate genetic features based on literature distributions."""
        
        # HBB mutation types (0=β+, 1=β0)
        # β0/β0 and β0/β+ more severe than β+/β+
        hbb_mutation = self.rng.choice([0, 1], size=n, p=[0.6, 0.4])
        
        # Functional score (lower = more severe)
        hbb_functional = self.rng.beta(2, 5, size=n)  # Skewed toward lower values
        hbb_functional = np.where(hbb_mutation == 1, 
                                  hbb_functional * 0.3,  # β0 mutations more severe
                                  hbb_functional * 0.7)  # β+ less severe
        
        # BCL11A rs1427407 (major HbF modifier)
        # TT=0, GT=1, GG=2; G allele increases HbF
        bcl11a = self.rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])
        
        # HBS1L-MYB rs9399137 (another major HbF QTL)
        hbs1l_myb = self.rng.choice([0, 1, 2], size=n, p=[0.35, 0.45, 0.2])
        
        # KLF1 variants (rare, ~5% prevalence)
        klf1 = self.rng.choice([0, 1], size=n, p=[0.95, 0.05])
        
        # HBG1/HBG2 promoter mutations (~10% prevalence)
        hbg_promoter = self.rng.choice([0, 1], size=n, p=[0.9, 0.1])
        
        return {
            'hbb_mutation_type': hbb_mutation,
            'hbb_functional_score': hbb_functional,
            'bcl11a_rs1427407_dosage': bcl11a,
            'hbs1l_myb_rs9399137_dosage': hbs1l_myb,
            'klf1_variant': klf1,
            'hbg1_promoter_mut': hbg_promoter
        }
    
    def _generate_epigenetic_features(self, n: int, genetic: dict) -> dict:
        """Generate epigenetic features correlated with genetics."""
        
        # DNA methylation at HBG loci (lower = more HbF)
        # Correlated with genetic modifiers
        base_methylation = self.rng.beta(3, 2, size=n)
        methylation = base_methylation - 0.15 * genetic['bcl11a_rs1427407_dosage'] / 2
        methylation = np.clip(methylation, 0, 1)
        
        # Histone acetylation (higher = more HbF)
        base_acetylation = self.rng.beta(2, 3, size=n)
        acetylation = base_acetylation + 0.2 * genetic['hbs1l_myb_rs9399137_dosage'] / 2
        acetylation = np.clip(acetylation, 0, 1)
        
        # miR-486-3p level (affects HbF regulation)
        mir_level = self.rng.normal(0.5, 0.15, size=n)
        mir_level = np.clip(mir_level, 0, 1)
        
        return {
            'dna_methylation_hbg': methylation,
            'histone_acetylation': acetylation,
            'mir_486_3p_level': mir_level
        }
    
    def _generate_clinical_features(self, n: int, genetic: dict, epigenetic: dict) -> dict:
        """Generate clinical features based on genetics and epigenetics."""
        
        # Age: pediatric to adult (0-70 years, peak 20-40)
        age = self.rng.gamma(shape=3, scale=10, size=n)
        age = np.clip(age, 0, 70)
        
        # Sex (balanced)
        sex = self.rng.choice([0, 1], size=n, p=[0.5, 0.5])
        
        # HbF percent (critical modifier)
        # Base HbF from genetic/epigenetic factors
        base_hbf = 15 + 25 * genetic['bcl11a_rs1427407_dosage'] / 2
        base_hbf += 15 * genetic['hbs1l_myb_rs9399137_dosage'] / 2
        base_hbf += 10 * genetic['klf1_variant']
        base_hbf += 8 * genetic['hbg1_promoter_mut']
        base_hbf -= 20 * epigenetic['dna_methylation_hbg']
        base_hbf += 15 * epigenetic['histone_acetylation']
        
        # Add noise
        hbf = base_hbf + self.rng.normal(0, 5, size=n)
        hbf = np.clip(hbf, 0, 95)
        
        # Severity based on genetics and HbF
        # Rule: high HbF = milder, β0/β0 = severe
        severity_score = 2.0  # Start at severe
        severity_score -= genetic['hbb_functional_score'] * 1.5
        severity_score -= hbf / 50.0  # HbF protective effect
        severity_score += 0.3 * (genetic['hbb_mutation_type'] == 1)
        
        # Convert to categories
        severity = np.zeros(n, dtype=int)
        severity[severity_score > 1.5] = 2  # Severe
        severity[(severity_score > 0.8) & (severity_score <= 1.5)] = 1  # Mild
        severity[severity_score <= 0.8] = 0  # Normal/mild
        
        # Hemoglobin (lower in severe cases)
        hb_base = 12.0 - 3.0 * (severity == 2) - 1.5 * (severity == 1)
        hb_base += hbf / 50.0  # HbF improves Hb
        hemoglobin = hb_base + self.rng.normal(0, 1.5, size=n)
        hemoglobin = np.clip(hemoglobin, 4, 16)
        
        # Transfusion frequency (dependent on severity)
        transfusion = np.zeros(n)
        transfusion[severity == 2] = self.rng.poisson(20, size=np.sum(severity == 2))
        transfusion[severity == 1] = self.rng.poisson(5, size=np.sum(severity == 1))
        transfusion[severity == 0] = self.rng.poisson(0.5, size=np.sum(severity == 0))
        transfusion = np.clip(transfusion, 0, 52)
        
        # Splenectomy (more common in severe cases)
        splenectomy_prob = 0.05 + 0.3 * (severity == 2) + 0.15 * (severity == 1)
        splenectomy = self.rng.random(n) < splenectomy_prob
        splenectomy = splenectomy.astype(int)
        
        # Ferritin (iron overload from transfusions)
        ferritin = 200 + 100 * transfusion + self.rng.normal(0, 300, size=n)
        ferritin = np.clip(ferritin, 10, 8000)
        
        # Drug treatment (hydroxyurea, more in moderate cases)
        drug_prob = 0.1 + 0.4 * (severity == 1) + 0.3 * (severity == 2)
        drug_treatment = self.rng.random(n) < drug_prob
        drug_treatment = drug_treatment.astype(int)
        
        # Drug boosts HbF slightly
        hbf += drug_treatment * self.rng.normal(5, 2, size=n)
        hbf = np.clip(hbf, 0, 95)
        
        # HbF target: what we want to achieve therapeutically
        # Aim for 25-30% HbF (known therapeutic threshold)
        hbf_target = np.where(
            severity == 2,
            np.minimum(hbf * 1.5, 35),  # Severe: significant increase needed
            np.where(
                severity == 1,
                np.minimum(hbf * 1.2, 28),  # Mild: moderate increase
                hbf  # Normal: maintain current
            )
        )
        hbf_target = np.clip(hbf_target, 0, 100)
        
        return {
            'age': age,
            'sex': sex,
            'hbf_percent': hbf,
            'hemoglobin_g_dl': hemoglobin,
            'transfusion_freq_per_year': transfusion,
            'splenectomy': splenectomy,
            'ferritin_ng_ml': ferritin,
            'drug_treatment': drug_treatment,
            'severity_label': severity,
            'HbF_target': hbf_target
        }
    
    def generate(self, n_samples: int = 1000) -> pd.DataFrame:
        """Generate complete synthetic dataset."""
        
        print(f"\nGenerating {n_samples} synthetic patient records...")
        print("="*60)
        
        # Generate features
        genetic = self._generate_genetic_profile(n_samples)
        epigenetic = self._generate_epigenetic_features(n_samples, genetic)
        clinical = self._generate_clinical_features(n_samples, genetic, epigenetic)
        
        # Combine all features
        data = {
            'patient_id': [f'PT{i:06d}' for i in range(n_samples)],
            **clinical,
            **genetic,
            **epigenetic
        }
        
        df = pd.DataFrame(data)
        
        # Reorder columns
        column_order = [
            'patient_id', 'age', 'sex',
            'hbb_mutation_type', 'hbb_functional_score',
            'bcl11a_rs1427407_dosage', 'hbs1l_myb_rs9399137_dosage',
            'klf1_variant', 'hbg1_promoter_mut',
            'dna_methylation_hbg', 'histone_acetylation', 'mir_486_3p_level',
            'drug_treatment', 'hbf_percent', 'hemoglobin_g_dl',
            'transfusion_freq_per_year', 'splenectomy', 'ferritin_ng_ml',
            'severity_label', 'HbF_target'
        ]
        
        df = df[column_order]
        
        # Print statistics
        print("\nDataset Statistics:")
        print("-" * 60)
        print(f"Total samples: {len(df)}")
        print(f"\nSeverity distribution:")
        for severity, label in {0: 'Normal', 1: 'Mild', 2: 'Severe'}.items():
            count = (df['severity_label'] == severity).sum()
            pct = count / len(df) * 100
            print(f"  {label:8s}: {count:4d} ({pct:5.1f}%)")
        
        print(f"\nMean HbF by severity:")
        for severity, label in {0: 'Normal', 1: 'Mild', 2: 'Severe'}.items():
            mean_hbf = df[df['severity_label'] == severity]['hbf_percent'].mean()
            print(f"  {label:8s}: {mean_hbf:5.1f}%")
        
        print(f"\nMean hemoglobin by severity:")
        for severity, label in {0: 'Normal', 1: 'Mild', 2: 'Severe'}.items():
            mean_hb = df[df['severity_label'] == severity]['hemoglobin_g_dl'].mean()
            print(f"  {label:8s}: {mean_hb:5.1f} g/dL")
        
        print("\n" + "="*60)
        print("✓ Dataset generation complete")
        
        return df
    
    def validate_clinical_plausibility(self, df: pd.DataFrame):
        """Check if generated data matches known clinical ranges."""
        
        print("\n" + "="*60)
        print("CLINICAL PLAUSIBILITY CHECK")
        print("="*60)
        
        checks = {
            'Age range': (df['age'].min() >= 0 and df['age'].max() <= 80, 
                         f"{df['age'].min():.1f} - {df['age'].max():.1f} years"),
            'HbF range': (df['hbf_percent'].min() >= 0 and df['hbf_percent'].max() <= 100,
                         f"{df['hbf_percent'].min():.1f}% - {df['hbf_percent'].max():.1f}%"),
            'Hemoglobin range': (df['hemoglobin_g_dl'].min() >= 3 and df['hemoglobin_g_dl'].max() <= 18,
                                f"{df['hemoglobin_g_dl'].min():.1f} - {df['hemoglobin_g_dl'].max():.1f} g/dL"),
            'Ferritin range': (df['ferritin_ng_ml'].min() >= 0 and df['ferritin_ng_ml'].max() <= 10000,
                              f"{df['ferritin_ng_ml'].min():.0f} - {df['ferritin_ng_ml'].max():.0f} ng/mL"),
            'Severe cases have lower Hb': (df[df['severity_label']==2]['hemoglobin_g_dl'].mean() <
                                          df[df['severity_label']==0]['hemoglobin_g_dl'].mean(),
                                          "✓" if df[df['severity_label']==2]['hemoglobin_g_dl'].mean() <
                                          df[df['severity_label']==0]['hemoglobin_g_dl'].mean() else "✗"),
            'Higher HbF in mild cases': (df[df['severity_label']==0]['hbf_percent'].mean() >
                                        df[df['severity_label']==2]['hbf_percent'].mean(),
                                        "✓" if df[df['severity_label']==0]['hbf_percent'].mean() >
                                        df[df['severity_label']==2]['hbf_percent'].mean() else "✗"),
        }
        
        all_passed = True
        for check_name, (passed, value) in checks.items():
            status = "✓" if passed else "✗"
            print(f"{status} {check_name:30s}: {value}")
            if not passed:
                all_passed = False
        
        print("="*60)
        if all_passed:
            print("✓ All clinical plausibility checks passed")
        else:
            print("⚠ Some checks failed - review data generation logic")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic beta-thalassemia dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--n-samples',
        type=int,
        default=1000,
        help='Number of patient records to generate'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='data/thalassemia_dataset.csv',
        help='Output CSV file path'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    parser.add_argument(
        '--validate',
        action='store_true',
        help='Perform clinical plausibility checks'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Generate data
    generator = ThalassemiaDataGenerator(random_state=args.seed)
    df = generator.generate(n_samples=args.n_samples)
    
    # Validate if requested
    if args.validate:
        generator.validate_clinical_plausibility(df)
    
    # Save
    df.to_csv(output_path, index=False)
    print(f"✓ Dataset saved to: {output_path}")
    print(f"\nTo use with the pipeline:")
    print(f"python experiment_pipeline.py --data {output_path} --output results/")


if __name__ == '__main__':
    main()