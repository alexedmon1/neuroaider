"""
Design matrix and contrast generation for neuroimaging statistics

Simplified interface for creating FSL-compatible design matrices and contrasts
from participant data files (CSV/TSV).
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
import pandas as pd
import numpy as np

from .validators import SubjectValidator

logger = logging.getLogger(__name__)


class DesignHelper:
    """
    Helper class for creating design matrices and contrasts

    Examples:
        # Load participant data
        helper = DesignHelper('participants.csv')

        # Add variables
        helper.add_covariate('age', mean_center=True)
        helper.add_categorical('sex', coding='effect', reference='F')
        helper.add_categorical('group', coding='effect', reference='control')

        # Add contrasts
        helper.add_contrast('age_positive', covariate='age', direction='+')
        helper.add_contrast('group_patient_vs_control', factor='group', level='patient')

        # Validate and save
        helper.validate(derivatives_dir='/study/derivatives')
        helper.save('design.mat', 'design.con')
    """

    def __init__(
        self,
        participants_file: Union[str, Path, pd.DataFrame],
        subject_column: str = 'participant_id',
        add_intercept: bool = True
    ):
        """
        Initialize design helper

        Args:
            participants_file: Path to CSV/TSV file or DataFrame with participant data
            subject_column: Column name containing subject IDs
            add_intercept: Include intercept column (default True). Set False for binary
                          group comparisons where you want to model group means directly.
        """
        # Load participants data
        if isinstance(participants_file, pd.DataFrame):
            self.df = participants_file.copy()
        else:
            participants_file = Path(participants_file)
            if not participants_file.exists():
                raise FileNotFoundError(f"Participants file not found: {participants_file}")

            # Auto-detect delimiter
            if participants_file.suffix == '.csv':
                self.df = pd.read_csv(participants_file)
            elif participants_file.suffix in ['.tsv', '.txt']:
                self.df = pd.read_csv(participants_file, sep='\t')
            else:
                # Try comma first, then tab
                try:
                    self.df = pd.read_csv(participants_file)
                except:
                    self.df = pd.read_csv(participants_file, sep='\t')

        self.subject_column = subject_column
        self.add_intercept = add_intercept
        self.covariates: List[Dict] = []
        self.factors: List[Dict] = []
        self.interactions: List[Dict] = []
        self.contrasts: List[Dict] = []
        self.ftests: List[Dict] = []
        self.design_matrix: Optional[np.ndarray] = None
        self.design_column_names: Optional[List[str]] = None
        self.validated = False

        logger.info(f"Loaded {len(self.df)} participants")
        logger.info(f"Available columns: {list(self.df.columns)}")

    def add_covariate(
        self,
        name: str,
        mean_center: bool = True,
        standardize: bool = False
    ):
        """
        Add continuous covariate to design

        Args:
            name: Column name in participants file
            mean_center: Center at mean (recommended for interactions)
            standardize: Z-score normalize (mean=0, std=1)
        """
        if name not in self.df.columns:
            raise ValueError(f"Column '{name}' not found in participants file")

        if not pd.api.types.is_numeric_dtype(self.df[name]):
            raise ValueError(f"Column '{name}' is not numeric")

        self.covariates.append({
            'name': name,
            'mean_center': mean_center,
            'standardize': standardize
        })
        logger.info(f"Added covariate: {name} (center={mean_center}, standardize={standardize})")

    def add_categorical(
        self,
        name: str,
        coding: str = 'effect',
        reference: Optional[str] = None
    ):
        """
        Add categorical factor to design

        Args:
            name: Column name in participants file
            coding: Coding scheme ('effect', 'dummy', or 'one-hot')
                - 'effect': Sum-to-zero (effect) coding (default, recommended for balanced designs)
                - 'dummy': Reference category = 0, others = 1 (good for unbalanced designs)
                - 'one-hot': Each level gets a column (not recommended unless you know what you're doing)
            reference: Reference category (for dummy coding)
        """
        if name not in self.df.columns:
            raise ValueError(f"Column '{name}' not found in participants file")

        if coding not in ['effect', 'dummy', 'one-hot']:
            raise ValueError(f"Coding must be 'effect', 'dummy', or 'one-hot', got '{coding}'")

        levels = sorted(self.df[name].unique())
        logger.info(f"Factor '{name}' has {len(levels)} levels: {levels}")

        if reference and reference not in levels:
            raise ValueError(f"Reference level '{reference}' not found in column '{name}'")

        self.factors.append({
            'name': name,
            'coding': coding,
            'reference': reference,
            'levels': levels
        })
        logger.info(f"Added factor: {name} (coding={coding}, reference={reference})")

    def add_interaction(self, var1: str, var2: str):
        """
        Add interaction term between two variables

        Both variables must have been previously added via add_covariate() or
        add_categorical(). The interaction columns are computed as element-wise
        products of the constituent variable columns.

        Args:
            var1: Name of first variable (covariate or factor)
            var2: Name of second variable (covariate or factor)

        Examples:
            helper.add_covariate('dose', mean_center=True)
            helper.add_categorical('PND', coding='effect', reference='P30')
            helper.add_interaction('dose', 'PND')
            # Creates columns: dose×PND_P60, dose×PND_P90
        """
        cov_names = [c['name'] for c in self.covariates]
        fac_names = [f['name'] for f in self.factors]
        all_names = cov_names + fac_names

        if var1 not in all_names:
            raise ValueError(
                f"Variable '{var1}' not found. "
                f"Add it first with add_covariate() or add_categorical(). "
                f"Available: {all_names}"
            )
        if var2 not in all_names:
            raise ValueError(
                f"Variable '{var2}' not found. "
                f"Add it first with add_covariate() or add_categorical(). "
                f"Available: {all_names}"
            )
        if var1 == var2:
            raise ValueError("Cannot create interaction of a variable with itself")

        self.interactions.append({'var1': var1, 'var2': var2})
        logger.info(f"Added interaction: {var1} × {var2}")

    def add_contrast(
        self,
        name: str,
        covariate: Optional[str] = None,
        direction: Optional[str] = None,
        factor: Optional[str] = None,
        level: Optional[str] = None,
        interaction: Optional[str] = None,
        vector: Optional[List[float]] = None
    ):
        """
        Add contrast to test

        Args:
            name: Contrast name
            covariate: Test covariate (provide covariate + direction)
            direction: '+' for positive, '-' for negative effect
            factor: Test factor level (provide factor + level)
            level: Level to test against reference
            interaction: Interaction column name (provide interaction + level + direction)
                e.g. 'dose×PND' with level='P60' and direction='+'
            vector: Custom contrast vector (advanced users)

        Examples:
            # Test positive age effect
            helper.add_contrast('age_positive', covariate='age', direction='+')

            # Test group difference
            helper.add_contrast('patient_vs_control', factor='group', level='patient')

            # Test interaction term
            helper.add_contrast('dose_x_PND_P60', interaction='dose×PND',
                              level='P60', direction='+')

            # Custom contrast
            helper.add_contrast('custom', vector=[0, 1, -1, 0])
        """
        if vector is not None:
            # Custom contrast vector
            self.contrasts.append({
                'name': name,
                'type': 'custom',
                'vector': vector
            })
            logger.info(f"Added custom contrast: {name}")

        elif interaction is not None:
            # Interaction contrast
            if direction not in ['+', '-']:
                raise ValueError("Direction must be '+' or '-' for interaction contrasts")
            if level is None:
                raise ValueError("Must provide level for interaction contrast")

            self.contrasts.append({
                'name': name,
                'type': 'interaction',
                'interaction': interaction,
                'level': level,
                'direction': direction
            })
            logger.info(f"Added interaction contrast: {name} ({interaction}_{level} {direction})")

        elif covariate is not None:
            # Covariate contrast
            if direction not in ['+', '-']:
                raise ValueError("Direction must be '+' or '-'")

            self.contrasts.append({
                'name': name,
                'type': 'covariate',
                'covariate': covariate,
                'direction': direction
            })
            logger.info(f"Added covariate contrast: {name} ({covariate} {direction})")

        elif factor is not None and level is not None:
            # Factor level contrast
            self.contrasts.append({
                'name': name,
                'type': 'factor',
                'factor': factor,
                'level': level
            })
            logger.info(f"Added factor contrast: {name} ({factor}: {level})")

        else:
            raise ValueError(
                "Must provide either:\n"
                "  - covariate + direction\n"
                "  - factor + level\n"
                "  - interaction + level + direction\n"
                "  - vector (custom)"
            )

    def add_binary_group_contrasts(
        self,
        factor_name: str,
        positive_name: Optional[str] = None,
        negative_name: Optional[str] = None
    ):
        """
        Automatically generate contrasts for binary group comparison (no intercept mode)

        For a binary factor with levels [A, B], creates:
        - Positive contrast: [1, -1, 0, 0, ...] (A > B)
        - Negative contrast: [-1, 1, 0, 0, ...] (B > A)

        This is designed for use with add_intercept=False and dummy coding.

        Args:
            factor_name: Name of binary categorical factor
            positive_name: Name for positive contrast (default: {factor_name}_positive)
            negative_name: Name for negative contrast (default: {factor_name}_negative)

        Raises:
            ValueError: If factor not found or doesn't have exactly 2 levels

        Example:
            helper = DesignHelper('participants.tsv', add_intercept=False)
            helper.add_categorical('group', coding='dummy')  # Has levels: [1, 2]
            helper.add_covariate('age', mean_center=True)
            helper.add_binary_group_contrasts('group')
            # Creates contrasts: group_positive [1, -1, 0] and group_negative [-1, 1, 0]
        """
        # Find factor in factors list
        factor = None
        for f in self.factors:
            if f['name'] == factor_name:
                factor = f
                break

        if not factor:
            raise ValueError(
                f"Factor '{factor_name}' not found. "
                f"Add it first with add_categorical()"
            )

        if len(factor['levels']) != 2:
            raise ValueError(
                f"Binary contrast generation requires exactly 2 levels. "
                f"Factor '{factor_name}' has {len(factor['levels'])} levels: {factor['levels']}"
            )

        if not self.add_intercept and factor['coding'] != 'dummy':
            logger.warning(
                f"Binary group contrasts are typically used with dummy coding "
                f"and no intercept, but factor '{factor_name}' uses '{factor['coding']}' coding"
            )

        # Must build design matrix first to get column order
        if self.design_matrix is None:
            self.build_design_matrix()

        # Find the two group columns
        levels = sorted(factor['levels'])
        col1_name = f"{factor_name}_{levels[0]}"
        col2_name = f"{factor_name}_{levels[1]}"

        if col1_name not in self.design_column_names or col2_name not in self.design_column_names:
            raise ValueError(
                f"Could not find columns for binary groups. Expected '{col1_name}' and '{col2_name}' "
                f"but design matrix has: {self.design_column_names}"
            )

        idx1 = self.design_column_names.index(col1_name)
        idx2 = self.design_column_names.index(col2_name)

        n_predictors = len(self.design_column_names)

        # Create positive contrast: group1 > group2
        positive_vector = [0.0] * n_predictors
        positive_vector[idx1] = 1.0
        positive_vector[idx2] = -1.0

        # Create negative contrast: group2 > group1
        negative_vector = [0.0] * n_predictors
        negative_vector[idx1] = -1.0
        negative_vector[idx2] = 1.0

        # Add contrasts
        pos_name = positive_name or f"{factor_name}_positive"
        neg_name = negative_name or f"{factor_name}_negative"

        self.add_contrast(pos_name, vector=positive_vector)
        self.add_contrast(neg_name, vector=negative_vector)

        logger.info(
            f"Added binary group contrasts for '{factor_name}': "
            f"'{pos_name}' ({col1_name} > {col2_name}) and "
            f"'{neg_name}' ({col2_name} > {col1_name})"
        )

    def add_ftest(
        self,
        name: str,
        contrasts: List[Union[str, int]]
    ):
        """
        Add an F-test that combines multiple t-contrasts.

        Each F-test specifies which t-contrasts (from add_contrast()) to include.
        The resulting F-test has degrees of freedom equal to the number of
        included contrasts.

        Args:
            name: F-test name (for reporting)
            contrasts: List of contrast names (str) or 1-based indices (int)
                to include in this F-test

        Examples:
            # By name
            helper.add_ftest('omnibus_dose', ['linear_pos', 'linear_neg',
                                               'quadratic_pos', 'quadratic_neg'])

            # By 1-based index (matching FSL convention)
            helper.add_ftest('deviation_from_linearity', [3, 4, 5, 6])

            # Mixed
            helper.add_ftest('linear_only', ['linear_pos', 'linear_neg'])
        """
        if not contrasts:
            raise ValueError("F-test must include at least one contrast")

        self.ftests.append({
            'name': name,
            'contrasts': contrasts
        })
        logger.info(f"Added F-test: {name} ({len(contrasts)} contrasts)")

    def build_ftest_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Build F-test specification matrix from added F-tests.

        Returns:
            Tuple of (ftest_matrix, ftest_names) where ftest_matrix has shape
            (n_ftests, n_contrasts) with 1s indicating included contrasts.

        Raises:
            ValueError: If no F-tests defined or contrast references invalid
        """
        if not self.ftests:
            raise ValueError("No F-tests defined. Use add_ftest() first.")

        if not self.contrasts:
            raise ValueError("No t-contrasts defined. F-tests require t-contrasts.")

        contrast_names = [c['name'] for c in self.contrasts]
        n_contrasts = len(contrast_names)
        n_ftests = len(self.ftests)

        ftest_matrix = np.zeros((n_ftests, n_contrasts), dtype=int)
        ftest_names = []

        for i, ftest in enumerate(self.ftests):
            ftest_names.append(ftest['name'])

            for ref in ftest['contrasts']:
                if isinstance(ref, int):
                    # 1-based index (FSL convention)
                    if ref < 1 or ref > n_contrasts:
                        raise ValueError(
                            f"F-test '{ftest['name']}': contrast index {ref} "
                            f"out of range (1-{n_contrasts})"
                        )
                    ftest_matrix[i, ref - 1] = 1
                elif isinstance(ref, str):
                    if ref not in contrast_names:
                        raise ValueError(
                            f"F-test '{ftest['name']}': contrast '{ref}' not found. "
                            f"Available: {contrast_names}"
                        )
                    ftest_matrix[i, contrast_names.index(ref)] = 1
                else:
                    raise ValueError(
                        f"F-test '{ftest['name']}': contrast reference must be "
                        f"str or int, got {type(ref)}"
                    )

        logger.info(f"F-test matrix shape: {ftest_matrix.shape}")
        logger.info(f"F-tests: {ftest_names}")

        return ftest_matrix, ftest_names

    def build_design_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Build design matrix from added covariates and factors

        Returns:
            Tuple of (design_matrix, column_names)
        """
        if len(self.covariates) == 0 and len(self.factors) == 0:
            raise ValueError("Must add at least one covariate or factor")

        columns = []
        column_names = []

        # Add intercept (optional)
        if self.add_intercept:
            columns.append(np.ones(len(self.df)))
            column_names.append('Intercept')

        # Add covariates
        for cov in self.covariates:
            values = self.df[cov['name']].values.astype(float)

            if cov['mean_center']:
                values = values - values.mean()

            if cov['standardize']:
                values = (values - values.mean()) / values.std()

            columns.append(values)
            column_names.append(cov['name'])

        # Add factors
        for factor in self.factors:
            name = factor['name']
            coding = factor['coding']
            levels = factor['levels']
            reference = factor['reference']

            if coding == 'effect':
                # Effect (sum-to-zero) coding
                # Create k-1 columns for k levels
                # Reference level coded as -1 in all columns
                if reference:
                    ref_idx = levels.index(reference)
                else:
                    ref_idx = 0
                    reference = levels[0]

                for i, level in enumerate(levels):
                    if i == ref_idx:
                        continue  # Skip reference level

                    col = np.zeros(len(self.df))
                    col[self.df[name] == level] = 1
                    col[self.df[name] == reference] = -1

                    columns.append(col)
                    column_names.append(f"{name}_{level}")

            elif coding == 'dummy':
                # Dummy coding
                # With intercept: Reference level = 0, others = 1 (k-1 columns)
                # Without intercept: Include all levels (k columns) for direct group mean modeling

                if self.add_intercept:
                    # Standard dummy coding: drop reference level
                    if reference:
                        ref_idx = levels.index(reference)
                    else:
                        ref_idx = 0
                        reference = levels[0]

                    for i, level in enumerate(levels):
                        if i == ref_idx:
                            continue  # Skip reference level

                        col = (self.df[name] == level).astype(float).values
                        columns.append(col)
                        column_names.append(f"{name}_{level}")
                else:
                    # No intercept: include ALL levels for direct group mean comparison
                    for level in levels:
                        col = (self.df[name] == level).astype(float).values
                        columns.append(col)
                        column_names.append(f"{name}_{level}")

            elif coding == 'one-hot':
                # One-hot encoding (not recommended with intercept)
                logger.warning(
                    f"One-hot encoding for {name} may cause multicollinearity "
                    "with intercept. Consider 'effect' or 'dummy' coding instead."
                )
                for level in levels:
                    col = (self.df[name] == level).astype(float).values
                    columns.append(col)
                    column_names.append(f"{name}_{level}")

        # Add interaction columns
        for interaction in self.interactions:
            var1 = interaction['var1']
            var2 = interaction['var2']

            cov_names = [c['name'] for c in self.covariates]
            fac_names = [f['name'] for f in self.factors]

            var1_is_cov = var1 in cov_names
            var2_is_cov = var2 in cov_names

            if var1_is_cov and var2_is_cov:
                # Covariate × Covariate: single product column
                idx1 = column_names.index(var1)
                idx2 = column_names.index(var2)
                columns.append(columns[idx1] * columns[idx2])
                column_names.append(f"{var1}×{var2}")

            elif var1_is_cov and not var2_is_cov:
                # Covariate × Factor: one column per factor level column
                cov_idx = column_names.index(var1)
                for cn_idx, cn in enumerate(column_names):
                    if cn.startswith(f"{var2}_"):
                        level_suffix = cn[len(f"{var2}_"):]
                        columns.append(columns[cov_idx] * columns[cn_idx])
                        column_names.append(f"{var1}×{var2}_{level_suffix}")

            elif not var1_is_cov and var2_is_cov:
                # Factor × Covariate: one column per factor level column
                cov_idx = column_names.index(var2)
                for cn_idx, cn in enumerate(list(column_names)):
                    if cn.startswith(f"{var1}_"):
                        level_suffix = cn[len(f"{var1}_"):]
                        columns.append(columns[cov_idx] * columns[cn_idx])
                        column_names.append(f"{var1}_{level_suffix}×{var2}")

            else:
                # Factor × Factor: product of all column pairs
                var1_cols = [(i, cn) for i, cn in enumerate(column_names)
                             if cn.startswith(f"{var1}_")]
                var2_cols = [(i, cn) for i, cn in enumerate(column_names)
                             if cn.startswith(f"{var2}_")]
                for i1, cn1 in var1_cols:
                    l1 = cn1[len(f"{var1}_"):]
                    for i2, cn2 in var2_cols:
                        l2 = cn2[len(f"{var2}_"):]
                        columns.append(columns[i1] * columns[i2])
                        column_names.append(f"{var1}_{l1}×{var2}_{l2}")

        # Stack into matrix
        design_matrix = np.column_stack(columns)

        self.design_matrix = design_matrix
        self.design_column_names = column_names

        logger.info(f"Design matrix shape: {design_matrix.shape}")
        logger.info(f"Columns: {column_names}")

        self._check_rank(design_matrix, column_names)

        return design_matrix, column_names

    def _describe_dependency(
        self, X: np.ndarray, names: List[str], col: int, independent: List[int]
    ) -> Optional[str]:
        """Express a dependent column as a combination of independent ones.

        Returns e.g. ``"group_cuprizone = batch_X + batch_Y + batch_Z"`` when the
        relation is a clean small-integer combination, else None. Least squares
        recovers the coefficients; they are only reported if they reproduce the
        column exactly, so nothing misleading is printed.
        """
        if not independent:
            return None
        basis = X[:, independent]
        coef, *_ = np.linalg.lstsq(basis, X[:, col], rcond=None)
        if not np.allclose(basis @ coef, X[:, col], atol=1e-8):
            return None
        terms = []
        for i, c in zip(independent, coef):
            if abs(c) < 1e-8:
                continue
            rounded = round(c)
            val = rounded if abs(c - rounded) < 1e-8 else round(c, 4)
            if val == 1:
                terms.append(f"+ {names[i]}")
            elif val == -1:
                terms.append(f"- {names[i]}")
            elif val > 0:
                terms.append(f"+ {val}*{names[i]}")
            else:
                terms.append(f"- {abs(val)}*{names[i]}")
        if not terms:
            return None
        body = " ".join(terms).lstrip("+ ").strip()
        return f"{names[col]} = {body}"

    def _check_rank(self, X: np.ndarray, names: List[str]) -> None:
        """Refuse a design that is not estimable, and say which columns collide.

        A rank-deficient design has no unique least-squares solution: the GLM is
        unidentifiable and downstream tools (randomise, FEAT) will either fail or
        silently return something that cannot be interpreted. That is worth
        catching HERE, when the design is written, rather than after a long fit.

        The common cause is two factors that encode the same partition -- e.g. a
        `batch` whose levels do not cross `group`, so group is a deterministic
        function of batch. Reporting only "rank deficient" leaves the user to
        find that themselves, so the dependent columns are named and, where the
        relation is exact, written out.

        Set ``helper.allow_rank_deficient = True`` to downgrade this to a warning
        (rarely what you want; a rank-deficient design is not estimable however
        it is obtained).
        """
        n_rows, n_cols = X.shape
        rank = int(np.linalg.matrix_rank(X))
        self.design_rank = rank
        if rank == n_cols:
            if n_rows < n_cols:
                logger.warning(
                    "Design has %d columns for %d rows -- full rank, but no "
                    "residual degrees of freedom.", n_cols, n_rows
                )
            return

        # Greedily find a maximal independent set, in column order, so the
        # columns reported as dependent are the LATER ones the user added.
        independent: List[int] = []
        for j in range(n_cols):
            trial = independent + [j]
            if np.linalg.matrix_rank(X[:, trial]) == len(trial):
                independent = trial
        dependent = [j for j in range(n_cols) if j not in independent]

        lines = [
            f"Design matrix is rank deficient: rank {rank} of {n_cols} columns "
            f"({n_rows} rows). The model is not estimable -- there is no unique "
            f"solution, so any fit is uninterpretable.",
            f"  independent columns: {[names[j] for j in independent]}",
            f"  redundant columns:   {[names[j] for j in dependent]}",
        ]
        for j in dependent:
            rel = self._describe_dependency(X, names, j, independent)
            if rel:
                lines.append(f"  exact relation: {rel}")
        lines.append(
            "  Drop one of the colliding factors, or combine their levels. This "
            "usually means two factors encode the same partition of subjects."
        )
        msg = "\n".join(lines)
        if getattr(self, "allow_rank_deficient", False):
            logger.warning(msg)
            return
        raise ValueError(msg)

    def build_contrast_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Build contrast matrix from added contrasts

        Returns:
            Tuple of (contrast_matrix, contrast_names)

        Raises:
            ValueError: If design matrix not built yet or contrasts invalid
        """
        if self.design_matrix is None:
            raise ValueError("Must build design matrix first (call build_design_matrix())")

        n_predictors = self.design_matrix.shape[1]
        contrast_vectors = []
        contrast_names = []

        for contrast in self.contrasts:
            name = contrast['name']
            ctype = contrast['type']

            if ctype == 'custom':
                # Custom vector
                vector = contrast['vector']
                if len(vector) != n_predictors:
                    raise ValueError(
                        f"Contrast '{name}' has {len(vector)} values "
                        f"but design matrix has {n_predictors} predictors"
                    )

            elif ctype == 'covariate':
                # Covariate contrast
                cov_name = contrast['covariate']
                direction = contrast['direction']

                # Find column index
                if cov_name not in self.design_column_names:
                    raise ValueError(f"Covariate '{cov_name}' not found in design matrix")

                idx = self.design_column_names.index(cov_name)
                vector = [0] * n_predictors
                vector[idx] = 1 if direction == '+' else -1

            elif ctype == 'factor':
                # Factor level contrast
                factor_name = contrast['factor']
                level = contrast['level']

                # Find column for this level
                col_name = f"{factor_name}_{level}"
                if col_name not in self.design_column_names:
                    raise ValueError(
                        f"Factor level '{col_name}' not found in design matrix. "
                        f"Available columns: {self.design_column_names}"
                    )

                idx = self.design_column_names.index(col_name)
                vector = [0] * n_predictors
                vector[idx] = 1

            elif ctype == 'interaction':
                # Interaction contrast
                interaction_name = contrast['interaction']
                level = contrast['level']
                direction = contrast['direction']

                # Build expected column name: interaction_name + '_' + level
                col_name = f"{interaction_name}_{level}"
                if col_name not in self.design_column_names:
                    raise ValueError(
                        f"Interaction column '{col_name}' not found in design matrix. "
                        f"Available columns: {self.design_column_names}"
                    )

                idx = self.design_column_names.index(col_name)
                vector = [0] * n_predictors
                vector[idx] = 1 if direction == '+' else -1

            contrast_vectors.append(vector)
            contrast_names.append(name)

        contrast_matrix = np.array(contrast_vectors)

        logger.info(f"Contrast matrix shape: {contrast_matrix.shape}")
        logger.info(f"Contrasts: {contrast_names}")

        return contrast_matrix, contrast_names

    def validate(
        self,
        derivatives_dir: Optional[Path] = None,
        file_pattern: Optional[str] = None,
        drop_missing: bool = True
    ) -> pd.DataFrame:
        """
        Validate subjects against imaging data

        Args:
            derivatives_dir: Directory with subject data
            file_pattern: Glob pattern to find subject files
            drop_missing: Remove subjects without imaging data

        Returns:
            Validated DataFrame with matched subjects
        """
        if derivatives_dir is None and file_pattern is None:
            logger.warning("No validation performed - no imaging data location provided")
            self.validated = True
            return self.df

        validator = SubjectValidator(
            derivatives_dir=derivatives_dir,
            file_pattern=file_pattern,
            subject_column=self.subject_column
        )

        self.df = validator.validate(self.df, drop_missing=drop_missing)

        if drop_missing:
            # Rebuild design matrix with filtered subjects
            if self.design_matrix is not None:
                logger.info("Rebuilding design matrix with validated subjects")
                self.build_design_matrix()

        self.validated = True
        return self.df

    def save(
        self,
        design_mat_file: Union[str, Path],
        design_con_file: Union[str, Path],
        design_fts_file: Optional[Union[str, Path]] = None,
        contrast_names_file: Optional[Union[str, Path]] = None,
        summary_file: Optional[Union[str, Path]] = None
    ):
        """
        Save design matrix, contrasts, and optionally F-tests to files

        Args:
            design_mat_file: Output file for design matrix (.mat)
            design_con_file: Output file for contrasts (.con)
            design_fts_file: Optional output file for F-tests (.fts).
                Written automatically if F-tests have been added via add_ftest().
                If None but F-tests exist, writes to same directory as design_con_file.
            contrast_names_file: Optional file for contrast names (.txt)
            summary_file: Optional JSON summary file (.json)
        """
        # Build matrices if not already done
        if self.design_matrix is None:
            self.build_design_matrix()

        design_mat, col_names = self.design_matrix, self.design_column_names
        contrast_mat, con_names = self.build_contrast_matrix()

        # Save design matrix in FSL vest format
        design_mat_file = Path(design_mat_file)
        design_mat_file.parent.mkdir(parents=True, exist_ok=True)
        with open(design_mat_file, 'w') as f:
            f.write(f"/NumWaves {design_mat.shape[1]}\n")
            f.write(f"/NumPoints {design_mat.shape[0]}\n")
            f.write("/Matrix\n")
            np.savetxt(f, design_mat, fmt='%.6f')
        logger.info(f"Saved design matrix: {design_mat_file}")

        # Save contrasts in FSL vest format
        design_con_file = Path(design_con_file)
        with open(design_con_file, 'w') as f:
            f.write(f"/NumWaves {contrast_mat.shape[1]}\n")
            f.write(f"/NumContrasts {contrast_mat.shape[0]}\n")
            f.write("/Matrix\n")
            np.savetxt(f, contrast_mat, fmt='%.6f')
        logger.info(f"Saved contrasts: {design_con_file}")

        # Save F-test specification if F-tests defined
        if self.ftests:
            ftest_mat, ftest_names = self.build_ftest_matrix()

            if design_fts_file is None:
                # Default: same directory and stem as .con file
                design_fts_file = Path(design_con_file).with_suffix('.fts')

            design_fts_file = Path(design_fts_file)
            with open(design_fts_file, 'w') as f:
                f.write(f"/NumWaves {ftest_mat.shape[1]}\n")
                f.write(f"/NumContrasts {ftest_mat.shape[0]}\n")
                f.write("/Matrix\n")
                for row in ftest_mat:
                    f.write(' '.join(str(v) for v in row) + '\n')
            logger.info(f"Saved F-tests: {design_fts_file}")

        # Save contrast names
        if contrast_names_file:
            contrast_names_file = Path(contrast_names_file)
            with open(contrast_names_file, 'w') as f:
                f.write('\n'.join(con_names))
            logger.info(f"Saved contrast names: {contrast_names_file}")

        # Save summary
        if summary_file:
            # Convert NumPy types to Python native types for JSON serialization
            def convert_to_native(obj):
                """Convert NumPy types to Python native types"""
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {k: convert_to_native(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_native(item) for item in obj]
                else:
                    return obj

            summary = {
                'n_subjects': len(self.df),
                'n_predictors': design_mat.shape[1],
                'n_contrasts': len(con_names),
                'n_ftests': len(self.ftests),
                'columns': col_names,
                'contrasts': con_names,
                'ftests': convert_to_native([
                    {'name': ft['name'], 'contrasts': ft['contrasts']}
                    for ft in self.ftests
                ]),
                'covariates': convert_to_native(self.covariates),
                'factors': convert_to_native(self.factors),
                'interactions': convert_to_native(self.interactions),
                'validated': self.validated,
                'group_counts': self.group_counts(),
            }
            if len(self.factors) > 1:
                summary['group_counts_crossed'] = self.group_counts_crossed()

            summary_file = Path(summary_file)
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2)
            logger.info(f"Saved summary: {summary_file}")

    def _level_counts(self, factor_name: str) -> pd.Series:
        """Subjects per level of one factor, in level order."""
        return self.df[factor_name].value_counts().sort_index()

    def _crossed_level_counts(self) -> pd.Series:
        """Subjects per combination of levels across every factor."""
        return self.df.groupby([f['name'] for f in self.factors]).size()

    def group_counts(self) -> Dict[str, Dict[str, int]]:
        """
        Subjects per level of each factor: ``{factor: {level: n}}``.

        Computed as the "Group breakdown" in write_description() is, so the
        JSON summary and the text description cannot disagree. Levels are
        keyed by their text (JSON keys are strings): ``str(level)``. Read with
        each factor's ``reference`` in the summary's ``factors``, this gives a
        downstream tool the n per group, and which group is the baseline, that
        a power calculation needs.
        """
        return {
            f['name']: {
                str(level): int(n)
                for level, n in self._level_counts(f['name']).items()
            }
            for f in self.factors
        }

    def group_counts_crossed(self) -> List[Dict]:
        """
        Subjects per combination of factor levels, for designs with more
        than one factor: ``[{'levels': {factor: level}, 'n': n}, ...]``.
        """
        names = [f['name'] for f in self.factors]
        cells = []
        for idx, n in self._crossed_level_counts().items():
            values = idx if isinstance(idx, tuple) else (idx,)
            cells.append({
                'levels': {name: str(v) for name, v in zip(names, values)},
                'n': int(n),
            })
        return cells

    def write_description(self, output_path: Union[str, Path]) -> None:
        """
        Write a human-readable description of the statistical design.

        Produces a text file documenting the sample, design matrix columns
        (with coding explanations), and contrast definitions with their
        resolved vectors.

        Args:
            output_path: Path to write the description file
        """
        # Ensure design and contrast matrices are built
        if self.design_matrix is None:
            self.build_design_matrix()
        contrast_matrix, contrast_names = self.build_contrast_matrix()

        lines = []

        # Header
        lines.append("DESIGN DESCRIPTION")
        lines.append("==================")
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        # Sample section
        lines.append("SAMPLE")
        lines.append("------")
        lines.append(f"N = {len(self.df)} subjects")

        # Group breakdown from factor columns
        factor_names = [f['name'] for f in self.factors]
        if factor_names:
            lines.append("")
            lines.append("  Group breakdown:")
            if len(factor_names) == 1:
                counts = self._level_counts(factor_names[0])
                for level, n in counts.items():
                    lines.append(f"    {factor_names[0]}={level}: {n}")
            else:
                counts = self._crossed_level_counts()
                for idx, n in counts.items():
                    if isinstance(idx, tuple):
                        label = ", ".join(
                            f"{name}={val}"
                            for name, val in zip(factor_names, idx)
                        )
                    else:
                        label = f"{factor_names[0]}={idx}"
                    lines.append(f"    {label}: {n}")

        lines.append("")

        # Design matrix section
        n_obs, n_pred = self.design_matrix.shape
        lines.append("DESIGN MATRIX")
        lines.append("-------------")
        lines.append(f"{n_obs} observations x {n_pred} predictors")
        lines.append("")

        for col_idx, col_name in enumerate(self.design_column_names):
            desc = self._describe_column(col_name, col_idx)
            lines.append(f"  Column {col_idx + 1}: {col_name} — {desc}")

        # Reference levels
        refs = [
            (f['name'], f['reference'] or f['levels'][0])
            for f in self.factors
            if f['coding'] in ('effect', 'dummy')
        ]
        if refs:
            lines.append("")
            lines.append("  Reference levels:")
            for name, ref in refs:
                lines.append(f"    {name}: {ref}")

        lines.append("")

        # Contrasts section
        lines.append("CONTRASTS")
        lines.append("---------")
        lines.append(f"{len(self.contrasts)} contrasts defined:")
        lines.append("")

        for i, (contrast, vector) in enumerate(
            zip(self.contrasts, contrast_matrix)
        ):
            vec_str = "[" + ", ".join(f"{v:g}" for v in vector) + "]"
            lines.append(f"  {i + 1}. {contrast['name']}: {vec_str}")
            explanation = self._explain_contrast(contrast, vector)
            lines.append(f"     Tests: {explanation}")
            lines.append("")

        # F-tests section
        if self.ftests:
            lines.append("F-TESTS")
            lines.append("-------")
            lines.append(f"{len(self.ftests)} F-tests defined:")
            lines.append("")

            ftest_mat, ftest_names = self.build_ftest_matrix()
            for i, (ftest, row) in enumerate(zip(self.ftests, ftest_mat)):
                included_contrasts = [
                    contrast_names[j] for j in range(len(row)) if row[j] == 1
                ]
                lines.append(f"  {i + 1}. {ftest['name']} ({len(included_contrasts)} df)")
                lines.append(f"     Includes: {', '.join(included_contrasts)}")
                vec_str = "[" + ", ".join(str(v) for v in row) + "]"
                lines.append(f"     Vector: {vec_str}")
                lines.append("")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines))
        logger.info(f"Saved design description: {output_path}")

    # ------------------------------------------------------------------ #
    # What the design means
    # ------------------------------------------------------------------ #
    def _factor_for_column(self, col_name: str):
        """(factor, level) when ``col_name`` is a factor-level column, else (None, None)."""
        if "×" in col_name:
            return None, None
        for factor in self.factors:
            prefix = f"{factor['name']}_"
            if col_name.startswith(prefix):
                level = col_name[len(prefix):]
                if level in [str(lv) for lv in factor['levels']]:
                    return factor, level
        return None, None

    @staticmethod
    def _reference(factor) -> str:
        return str(factor['reference'] or factor['levels'][0])

    def _column_kind(self, col_name: str) -> str:
        if col_name == "Intercept":
            return "intercept"
        if "×" in col_name:
            return "interaction"
        if any(col_name == c['name'] for c in self.covariates):
            return "covariate"
        return "group"

    def _describe_column(self, col_name: str, col_idx: int) -> str:
        """Return a human-readable description of a design matrix column."""
        if col_name == "Intercept":
            return "Constant term (1 for all subjects)"

        # Check covariates
        for cov in self.covariates:
            if col_name == cov['name']:
                parts = [f"{cov['name']}, continuous"]
                if cov['standardize']:
                    parts.append("(z-scored)")
                elif cov['mean_center']:
                    parts.append("(mean-centered)")
                return " ".join(parts)

        factor, level = self._factor_for_column(col_name)
        if factor is not None:
            name = factor['name']
            if factor['coding'] == 'dummy' and self.add_intercept:
                ref = self._reference(factor)
                return (f"Dummy coding (ref={ref}). 1 if {name} is {level}, 0 otherwise "
                        f"-- its weight is the {level} - {ref} difference.")
            if factor['coding'] == 'dummy':
                return (f"1 if {name} is {level}, 0 otherwise -- without an intercept its "
                        f"weight is the {level} group mean.")
            if factor['coding'] == 'effect':
                ref = self._reference(factor)
                return (f"Effect coding (ref={ref}). +1 if {name} is {level}, "
                        f"-1 if {ref}, 0 otherwise.")
            if factor['coding'] == 'one-hot':
                return f"One-hot. 1 if {name} is {level}, 0 otherwise."

        # Check interactions
        if "×" in col_name:
            return f"Interaction term ({col_name.replace('×', ' x ')}): product of its parts"

        return "Design column"

    def _contrast_meaning(self, contrast: dict, vector) -> dict:
        """``{tests, test_kind[, group_a, group_b]}`` for one contrast.

        ``test_kind`` is ``two_group`` only when the vector compares two group
        means (a dummy-coded level against its reference, or +1/-1 on two
        group-mean or level columns of one factor); ``group_a`` is the group that
        is higher when the statistic is positive.
        """
        ctype = contrast['type']
        names = self.design_column_names
        nonzero = [(names[i], float(v)) for i, v in enumerate(vector) if v != 0]

        if ctype == 'covariate':
            sign = "Positive" if contrast['direction'] == '+' else "Negative"
            return {"tests": f"{sign} association with {contrast['covariate']}",
                    "test_kind": "regression"}

        if ctype == 'interaction':
            sign = "positive" if contrast['direction'] == '+' else "negative"
            return {"tests": (f"Interaction {contrast['interaction'].replace('×', ' x ')} "
                              f"at {contrast['level']} ({sign})"),
                    "test_kind": "interaction"}

        if ctype in ('factor', 'custom') and len(nonzero) == 1:
            col, val = nonzero[0]
            if col == "Intercept":
                return {"tests": f"Mean {'>' if val > 0 else '<'} 0 (one-sample)",
                        "test_kind": "one_sample"}
            if any(col == c['name'] for c in self.covariates):
                sign = "Positive" if val > 0 else "Negative"
                return {"tests": f"{sign} association with {col}", "test_kind": "regression"}
            factor, level = self._factor_for_column(col)
            if factor is not None and factor['coding'] == 'dummy' and self.add_intercept:
                ref = self._reference(factor)
                a, b = (level, ref) if val > 0 else (ref, level)
                return {"tests": f"{factor['name']} {a} > {b}", "test_kind": "two_group",
                        "group_a": a, "group_b": b}
            if factor is not None and factor['coding'] == 'effect':
                return {"tests": (f"{factor['name']} {level} {'>' if val > 0 else '<'} "
                                  f"the grand mean (effect coding)"),
                        "test_kind": "custom"}

        if len(nonzero) == 2:
            (c1, v1), (c2, v2) = nonzero
            f1, l1 = self._factor_for_column(c1)
            f2, l2 = self._factor_for_column(c2)
            same = f1 is not None and f2 is not None and f1['name'] == f2['name']
            means = same and (not self.add_intercept or f1['coding'] in ('dummy', 'one-hot'))
            if means and v1 == -v2:
                a, b = (l1, l2) if v1 > 0 else (l2, l1)
                return {"tests": f"{f1['name']} {a} > {b}", "test_kind": "two_group",
                        "group_a": a, "group_b": b}

        weights = " ".join(f"{v:+g}*{c}" for c, v in nonzero)
        return {"tests": f"Weighted combination: {weights}", "test_kind": "custom"}

    def _explain_contrast(self, contrast: dict, vector: np.ndarray) -> str:
        """Return a human-readable explanation of what a contrast tests."""
        return self._contrast_meaning(contrast, vector)["tests"]

    def describe(self) -> Dict:
        """The design as a record: every row, column and contrast, with meaning.

        Returns a dict in neurofaune's design-record schema
        (``neurofaune.design/1``; ``neurofaune.analysis.stats.design_record``):
        the subject id of each row, what each column codes, and for each
        contrast its vector, what it tests and its test kind. Write it beside
        the matrices with ``design_record.write_design_record(design_dir,
        helper.describe())``, which also checks it against them.
        """
        if self.design_matrix is None:
            self.build_design_matrix()
        contrast_matrix, contrast_names = self.build_contrast_matrix()

        factor_names = [f['name'] for f in self.factors]
        groups = None
        if factor_names:
            counts = self.df.groupby(factor_names).size()
            groups = {}
            for idx, n in counts.items():
                key = idx if isinstance(idx, tuple) else (idx,)
                label = (str(key[0]) if len(factor_names) == 1 else
                         ", ".join(f"{nm}={v}" for nm, v in zip(factor_names, key)))
                groups[label] = int(n)

        columns = [{"index": i + 1, "name": name,
                    "meaning": self._describe_column(name, i),
                    "kind": self._column_kind(name)}
                   for i, name in enumerate(self.design_column_names)]
        contrasts = []
        for i, (contrast, vector) in enumerate(zip(self.contrasts, contrast_matrix)):
            entry = {"index": i + 1, "name": contrast['name'],
                     "vector": [float(v) for v in vector]}
            entry.update(self._contrast_meaning(contrast, vector))
            contrasts.append(entry)

        record = {
            "schema": "neurofaune.design/1",
            "n": int(self.design_matrix.shape[0]),
            "rows": {"ids": [str(s) for s in self.df[self.subject_column]]}
                    if self.subject_column in self.df.columns else {},
            "columns": columns,
            "contrasts": contrasts,
        }
        if groups:
            record["groups"] = groups
        refs = [f"{f['name']}: reference {self._reference(f)} ({f['coding']} coding)"
                for f in self.factors if f['coding'] in ('effect', 'dummy') and self.add_intercept]
        if refs:
            record["notes"] = refs
        if self.ftests:
            ftest_mat, _ = self.build_ftest_matrix()
            record["ftests"] = [
                {"index": i + 1, "name": ft['name'],
                 "contrasts": [j + 1 for j, v in enumerate(row) if v],
                 "tests": "Any of: " + ", ".join(contrast_names[j]
                                                  for j, v in enumerate(row) if v)}
                for i, (ft, row) in enumerate(zip(self.ftests, ftest_mat))]
        return record

    def summary(self) -> str:
        """
        Get text summary of design

        Returns:
            Formatted summary string
        """
        lines = []
        lines.append("=" * 60)
        lines.append("DESIGN SUMMARY")
        lines.append("=" * 60)
        lines.append(f"Subjects: {len(self.df)}")
        lines.append("")

        if self.covariates:
            lines.append("Covariates:")
            for cov in self.covariates:
                center = " (centered)" if cov['mean_center'] else ""
                std = " (standardized)" if cov['standardize'] else ""
                lines.append(f"  - {cov['name']}{center}{std}")
            lines.append("")

        if self.factors:
            lines.append("Factors:")
            for fac in self.factors:
                lines.append(f"  - {fac['name']} ({fac['coding']} coding)")
                lines.append(f"    Levels: {fac['levels']}")
                if fac['reference']:
                    lines.append(f"    Reference: {fac['reference']}")
            lines.append("")

        if self.interactions:
            lines.append("Interactions:")
            for inter in self.interactions:
                lines.append(f"  - {inter['var1']} × {inter['var2']}")
            lines.append("")

        if self.design_matrix is not None:
            lines.append(f"Design Matrix: {self.design_matrix.shape}")
            lines.append(f"  Columns: {self.design_column_names}")
            lines.append("")

        if self.contrasts:
            lines.append(f"Contrasts ({len(self.contrasts)}):")
            for i, con in enumerate(self.contrasts):
                lines.append(f"  {i+1}. {con['name']}")
            lines.append("")

        if self.ftests:
            lines.append(f"F-tests ({len(self.ftests)}):")
            contrast_names = [c['name'] for c in self.contrasts]
            for ft in self.ftests:
                included = []
                for ref in ft['contrasts']:
                    if isinstance(ref, int):
                        included.append(contrast_names[ref - 1] if ref <= len(contrast_names) else f"#{ref}")
                    else:
                        included.append(ref)
                lines.append(f"  - {ft['name']} [{', '.join(included)}]")
            lines.append("")

        lines.append(f"Validated: {self.validated}")
        lines.append("=" * 60)

        return '\n'.join(lines)
