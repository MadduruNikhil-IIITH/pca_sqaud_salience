import pandas as pd
import numpy as np
import os
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle

# Import all feature extractors
from features.basic_features import BasicFeatureExtractor
from features.char_diversity_features import CharDiversityFeatureExtractor
from features.pos_features import POSFeatureExtractor
from features.syntax_features import SyntaxFeatureExtractor
from features.dialogue_features import DialogueFeatureExtractor
from features.pronoun_features import PronounFeatureExtractor
from features.temporal_features import TemporalFeatureExtractor
from features.narrative_features import NarrativeFeatureExtractor
from features.academic_features import AcademicFeatureExtractor
from features.punctuation_features import PunctuationFeatureExtractor
from features.discourse_features import DiscourseFeatureExtractor
from features.readability_features import ReadabilityFeatureExtractor
from features.polarity_features import PolarityFeatureExtractor
from features.concreteness_features import ConcretenessFeatureExtractor


class FeatureExtractor:
    """Main feature extractor that combines all feature groups with RFECV support"""
    
    def __init__(self, feature_groups='all', 
                 polarity_lexicon_path='DPLp-EN_lrec2016.txt',
                 concreteness_lexicon_path='Concreteness_ratings_Brysbaert_et_al_BRM.txt'):
        """
        Initialize the feature extractor with specified feature groups.
        
        Parameters:
        -----------
        feature_groups : list or str
            List of feature groups to extract. Use 'all' for all features.
            Available groups: ['basic', 'char_diversity', 'pos', 'syntax', 
                             'dialogue', 'pronouns', 'temporal', 'narrative',
                             'academic', 'punctuation', 'discourse', 'readability',
                             'polarity', 'concreteness']
        polarity_lexicon_path : str
            Path to DPLp-EN lexicon file
        concreteness_lexicon_path : str
            Path to Brysbaert concreteness ratings file
        """
        self.available_groups = {
            'basic': BasicFeatureExtractor,
            'char_diversity': CharDiversityFeatureExtractor,
            'pos': POSFeatureExtractor,
            'syntax': SyntaxFeatureExtractor,
            'dialogue': DialogueFeatureExtractor,
            'pronouns': PronounFeatureExtractor,
            'temporal': TemporalFeatureExtractor,
            'narrative': NarrativeFeatureExtractor,
            'academic': AcademicFeatureExtractor,
            'punctuation': PunctuationFeatureExtractor,
            'discourse': DiscourseFeatureExtractor,
            'readability': ReadabilityFeatureExtractor,
            'polarity': lambda: PolarityFeatureExtractor(polarity_lexicon_path),
            'concreteness': lambda: ConcretenessFeatureExtractor(concreteness_lexicon_path)
        }
        
        # Set feature groups to use
        if feature_groups == 'all':
            self.feature_groups = list(self.available_groups.keys())
        else:
            self.feature_groups = [g for g in feature_groups if g in self.available_groups]
        
        # Initialize selected extractors
        self.extractors = {}
        for group in self.feature_groups:
            extractor_class = self.available_groups[group]
            # Handle lambda functions for lexicon-based extractors
            if callable(extractor_class) and not isinstance(extractor_class, type):
                self.extractors[group] = extractor_class()
            else:
                self.extractors[group] = extractor_class()
        
        # RFECV attributes
        self.rfecv = None
        self.selected_features = None
        self.feature_rankings = None
    
    def extract_features(self, text):
        """Extract all selected features from a single text"""
        features = {}
        
        for group_name, extractor in self.extractors.items():
            try:
                group_features = extractor.extract(text)
                features.update(group_features)
            except Exception as e:
                print(f"Error extracting {group_name} features: {e}")
        
        return features
    
    def extract_features_from_dataframe(self, df, text_column, label_column=None, cache_file=None):
        """
        Extract features from a DataFrame
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing text data
        text_column : str
            Name of the column containing text
        label_column : str, optional
            Name of the label column
        cache_file : str, optional
            Path to cache extracted features
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with extracted features
        """
        if cache_file and os.path.exists(cache_file):
            print(f"Loading cached features from {cache_file}")
            return pd.read_csv(cache_file)
        
        print(f"Extracting features from {len(df)} texts...")
        print(f"Selected feature groups: {self.feature_groups}")
        
        features_list = []
        
        for i, text in enumerate(df[text_column]):
            if i % 10 == 0:
                print(f"Processing text {i+1}/{len(df)}")
            
            try:
                features = self.extract_features(text)
                if label_column and label_column in df.columns:
                    features['label'] = df.iloc[i][label_column]
                features_list.append(features)
            except Exception as e:
                print(f"Error processing text {i}: {e}")
                features_list.append({})
        
        features_df = pd.DataFrame(features_list)
        features_df = features_df.fillna(0)
        
        if cache_file:
            features_df.to_csv(cache_file, index=False)
            print(f"Saved features to {cache_file}")
        
        print(f"Extracted {features_df.shape[1]} features from {features_df.shape[0]} texts")
        
        return features_df
    
    def perform_rfecv(self, X, y, 
                      estimator=None, 
                      cv=5, 
                      scoring='accuracy',
                      min_features_to_select=10,
                      step=1,
                      n_jobs=-1,
                      verbose=1):
        """
        Perform Recursive Feature Elimination with Cross-Validation
        
        Parameters:
        -----------
        X : pandas.DataFrame or numpy.ndarray
            Feature matrix
        y : pandas.Series or numpy.ndarray
            Target labels
        estimator : sklearn estimator, optional
            The estimator to use for feature selection. 
            Default: RandomForestClassifier with 100 trees
        cv : int or cross-validation generator
            Cross-validation strategy
        scoring : str
            Scoring metric (e.g., 'accuracy', 'f1_macro', 'roc_auc')
        min_features_to_select : int
            Minimum number of features to select
        step : int or float
            Number/proportion of features to remove at each iteration
        n_jobs : int
            Number of parallel jobs
        verbose : int
            Verbosity level
        
        Returns:
        --------
        tuple : (selected_X, selected_feature_names, rfecv_object)
            - selected_X: DataFrame with only selected features
            - selected_feature_names: List of selected feature names
            - rfecv_object: Fitted RFECV object
        """
        print("\n" + "="*60)
        print("Starting Recursive Feature Elimination with Cross-Validation")
        print("="*60)
        
        # Convert to numpy array if DataFrame
        if isinstance(X, pd.DataFrame):
            feature_names = X.columns.tolist()
            X_array = X.values
        else:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]
            X_array = X
        
        # Default estimator
        if estimator is None:
            estimator = RandomForestClassifier(
                n_estimators=100, 
                random_state=42, 
                n_jobs=n_jobs,
                class_weight='balanced'
            )
        
        # Setup cross-validation
        if isinstance(cv, int):
            cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        # Perform RFECV
        print(f"\nInitial number of features: {X_array.shape[1]}")
        print(f"Estimator: {estimator.__class__.__name__}")
        print(f"Scoring metric: {scoring}")
        print(f"Minimum features to select: {min_features_to_select}")
        print(f"CV folds: {cv.n_splits if hasattr(cv, 'n_splits') else cv}")
        
        self.rfecv = RFECV(
            estimator=estimator,
            step=step,
            cv=cv,
            scoring=scoring,
            min_features_to_select=min_features_to_select,
            n_jobs=n_jobs,
            verbose=verbose
        )
        
        # Fit RFECV
        print("\nFitting RFECV (this may take a while)...")
        self.rfecv.fit(X_array, y)
        
        # Get selected features
        self.selected_features = [name for name, selected in 
                                 zip(feature_names, self.rfecv.support_) if selected]
        self.feature_rankings = dict(zip(feature_names, self.rfecv.ranking_))
        
        # Create output DataFrame
        if isinstance(X, pd.DataFrame):
            X_selected = X[self.selected_features]
        else:
            X_selected = pd.DataFrame(
                X_array[:, self.rfecv.support_],
                columns=self.selected_features
            )
        
        # Print results
        print("\n" + "="*60)
        print("RFECV Results")
        print("="*60)
        print(f"Optimal number of features: {self.rfecv.n_features_}")
        print(f"Features selected: {len(self.selected_features)}/{len(feature_names)}")
        print(f"Best CV score: {np.max(self.rfecv.cv_results_['mean_test_score']):.4f}")
        
        # Show top eliminated features
        eliminated_features = sorted(
            [(name, rank) for name, rank in self.feature_rankings.items() if rank > 1],
            key=lambda x: x[1],
            reverse=True
        )
        
        if eliminated_features:
            print(f"\nTop 10 eliminated features (worst to best):")
            for name, rank in eliminated_features[:10]:
                print(f"  {name}: Rank {rank}")
        
        return X_selected, self.selected_features, self.rfecv
    
    def save_rfecv_results(self, filepath='rfecv_results.pkl'):
        """Save RFECV results to file"""
        if self.rfecv is None:
            print("No RFECV results to save. Run perform_rfecv first.")
            return
        
        results = {
            'rfecv': self.rfecv,
            'selected_features': self.selected_features,
            'feature_rankings': self.feature_rankings,
            'cv_results': self.rfecv.cv_results_
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(results, f)
        print(f"RFECV results saved to {filepath}")
    
    def load_rfecv_results(self, filepath='rfecv_results.pkl'):
        """Load RFECV results from file"""
        try:
            with open(filepath, 'rb') as f:
                results = pickle.load(f)
            
            self.rfecv = results['rfecv']
            self.selected_features = results['selected_features']
            self.feature_rankings = results['feature_rankings']
            
            print(f"RFECV results loaded from {filepath}")
            print(f"Selected features: {len(self.selected_features)}")
        except FileNotFoundError:
            print(f"File not found: {filepath}")
        except Exception as e:
            print(f"Error loading RFECV results: {e}")
    
    def transform_with_rfecv(self, X):
        """Transform feature matrix using fitted RFECV"""
        if self.rfecv is None:
            raise ValueError("RFECV not fitted. Run perform_rfecv first.")
        
        if isinstance(X, pd.DataFrame):
            return X[self.selected_features]
        else:
            return pd.DataFrame(
                self.rfecv.transform(X),
                columns=self.selected_features
            )
    
    def plot_rfecv_results(self, save_path=None):
        """Plot RFECV cross-validation scores"""
        if self.rfecv is None:
            print("No RFECV results to plot. Run perform_rfecv first.")
            return
        
        try:
            import matplotlib.pyplot as plt
            
            n_features = range(
                self.rfecv.min_features_to_select,
                len(self.rfecv.cv_results_['mean_test_score']) + self.rfecv.min_features_to_select
            )
            
            plt.figure(figsize=(10, 6))
            plt.plot(n_features, self.rfecv.cv_results_['mean_test_score'], marker='o')
            plt.xlabel('Number of Features Selected')
            plt.ylabel(f'Cross-Validation Score')
            plt.title('RFECV: Feature Selection Performance')
            plt.axvline(x=self.rfecv.n_features_, color='r', linestyle='--', 
                       label=f'Optimal: {self.rfecv.n_features_} features')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Plot saved to {save_path}")
            
            plt.show()
        except ImportError:
            print("matplotlib not installed. Install with: pip install matplotlib")
    
    def get_feature_names(self, group=None):
        """Get names of features for a specific group or all selected groups"""
        if group and group in self.extractors:
            dummy_text = "This is a sample text. It has two sentences."
            features = self.extractors[group].extract(dummy_text)
            return list(features.keys())
        else:
            # Return all features for selected groups
            dummy_text = "This is a sample text. It has two sentences."
            features = self.extract_features(dummy_text)
            return list(features.keys())