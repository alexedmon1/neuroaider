# neuroaider

A standalone tool for creating design matrices and contrasts for neuroimaging statistical analysis.

## Features

- **CSV/TSV Support**: Load participant data from any delimited file format
- **Subject Validation**: Verify subjects have corresponding imaging data before analysis
- **Automatic Contrast Generation**: Create common contrasts without manual vector specification
- **Multiple Coding Schemes**: Effect (sum-to-zero), dummy, and one-hot coding for categorical variables
- **FSL Compatible**: Generates `.mat`, `.con`, and `.fts` files ready for FSL randomise, TBSS, etc.
- **F-tests**: Combine multiple t-contrasts into F-tests for omnibus and multi-df hypothesis testing
- **Interaction Terms**: Covariate×factor, covariate×covariate, and factor×factor interactions
- **Type Safe**: Full validation and helpful error messages

## Quick Start

```python
from neuroaider import DesignHelper

# Load participant data
helper = DesignHelper('participants.csv')

# Add variables
helper.add_covariate('age', mean_center=True)
helper.add_categorical('sex', coding='effect')
helper.add_categorical('group', coding='effect')

# Add contrasts
helper.add_contrast('age_positive', covariate='age', direction='+')
helper.add_contrast('group_patient_vs_control', factor='group', level='patient')

# Validate subjects
helper.validate(derivatives_dir='/study/derivatives', drop_missing=True)

# Save design files
helper.save('design.mat', 'design.con', 'contrast_names.txt')
```

## Installation

```bash
# Using pip
pip install neuroaider

# Using uv
uv add neuroaider

# From source
git clone https://github.com/alexedmon1/neuroaider.git
cd neuroaider
pip install -e .
```

## Command-Line Interface (CLI)

For command-line users, `neuroaider` provides a CLI to generate design files without writing Python code. This is especially useful for quick analyses or integration into shell scripts. The CLI is intended for use with FSL's `randomise`.

**Basic Usage:**

```bash
neuroaider participants.csv \
    --output-mat design.mat \
    --output-con design.con \
    --covariate age mean_center=True \
    --categorical group coding=effect reference=control \
    --contrast age_positive covariate age + \
    --contrast patient_vs_control factor group patient
```

**Options:**

- `participants_file`: Path to your CSV or TSV file.
- `--output-mat`: Output path for the design matrix.
- `--output-con`: Output path for the contrast matrix.
- `--subject-column`: Name of the subject ID column (default: `participant_id`).
- `--no-intercept`: Disable the intercept in the design matrix.
- `--covariate`: Add a covariate (e.g., `age mean_center=True`).
- `--categorical`: Add a categorical factor (e.g., `group coding=effect reference=control`).
- `--contrast`: Add a contrast (e.g., `age_pos covariate age +`).
- `--validate-by-dir`: Validate subjects against a derivatives directory.
- `--output-names`: Save contrast names to a text file.
- `--output-summary`: Save a design summary to a JSON file.
- `-v, --verbose`: Increase output verbosity.

## Usage Examples

### VBM/TBSS Analysis

```python
from neuroaider import DesignHelper

# Load data
helper = DesignHelper('participants.tsv')

# Add covariates with mean-centering (recommended)
helper.add_covariate('age', mean_center=True)
helper.add_covariate('education_years', mean_center=True)

# Add factors with effect coding (sum-to-zero)
helper.add_categorical('sex', coding='effect')  # Reference: first level
helper.add_categorical('group', coding='effect', reference='control')

# Generate contrasts automatically
helper.add_contrast('age_positive', covariate='age', direction='+')
helper.add_contrast('age_negative', covariate='age', direction='-')
helper.add_contrast('patient_vs_control', factor='group', level='patient')

# Validate against VBM data
helper.validate(
    file_pattern='/study/vbm/subjects/*_GM_mni_smooth.nii.gz',
    drop_missing=True
)

# View summary
print(helper.summary())

# Save
helper.save('design.mat', 'design.con', summary_file='design_summary.json')
```

### Custom Contrasts

For advanced users who need specific contrast vectors:

```python
helper = DesignHelper('participants.csv')

# Add variables
helper.add_covariate('age', mean_center=True)
helper.add_categorical('group', coding='effect')

# Build design to see column order
helper.build_design_matrix()
print(f"Columns: {helper.design_column_names}")
# Output: ['Intercept', 'age', 'group_patient']

# Add custom contrast
# Test age effect in patients only
helper.add_contrast(
    name='age_in_patients',
    vector=[0, 1, 1]  # Age + group interaction
)

helper.save('design.mat', 'design.con')
```

## Coding Schemes

### Effect Coding (Recommended)

Sum-to-zero coding where reference level = -1, test level = 1:
- Good for balanced designs
- Compares each level to grand mean
- Default in most stats packages

```python
helper.add_categorical('group', coding='effect', reference='control')
# control = -1, patient = 1
```

### Dummy Coding

Reference level = 0, test level = 1:
- Good for unbalanced designs
- Compares each level to reference
- Common in regression

```python
helper.add_categorical('group', coding='dummy', reference='control')
# control = 0, patient = 1
```

### Binary Group Comparison (No Intercept)

**NEW**: For direct binary group mean comparisons without intercept:

```python
# Initialize with no intercept
helper = DesignHelper('participants.tsv', add_intercept=False)

# Add binary categorical variable (e.g., Controlled vs Uncontrolled)
helper.add_categorical('group', coding='dummy')  # levels: [1, 2]

# Add covariates
helper.add_covariate('age', mean_center=True)
helper.add_covariate('sex', mean_center=True)

# Automatically generate binary group contrasts
helper.add_binary_group_contrasts('group')
# Creates: group_positive [1, -1, 0, 0] and group_negative [-1, 1, 0, 0]
```

**Why use this?**
- Models group means directly instead of group differences
- Statistically appropriate for categorical group comparisons
- Contrasts test: Group1 > Group2 and Group2 > Group1
- Equivalent to t-test when no covariates present

**Design Matrix Structure:**
```
          group_1  group_2  age   sex
Subject1:    1       0     -5.2   0.1
Subject2:    1       0      3.1  -0.9
Subject3:    0       1     -2.1   0.1
Subject4:    0       1      4.2  -0.9
```

**Contrast Vectors:**
- `group_positive`: `[1, -1, 0, 0]` → Group1 > Group2
- `group_negative`: `[-1, 1, 0, 0]` → Group2 > Group1

### One-Hot Encoding

Each level gets its own column (not recommended with intercept):
- Creates multicollinearity issues
- Only use if you know what you're doing

## Subject Validation

Validate participants against imaging data in two ways:

### Option 1: Derivatives Directory

```python
helper.validate(
    derivatives_dir='/study/derivatives',
    drop_missing=True
)
# Looks for subject folders in derivatives directory
```

### Option 2: File Pattern

```python
helper.validate(
    file_pattern='/study/vbm/subjects/*_GM_mni_smooth.nii.gz',
    drop_missing=True
)
# Extracts subject IDs from filenames
```

## API Reference

### `DesignHelper`

Main class for creating design matrices.

**Methods:**
- `add_covariate(name, mean_center=True, standardize=False)` - Add continuous variable
- `add_categorical(name, coding='effect', reference=None)` - Add categorical variable
- `add_interaction(var1, var2)` - Add interaction between two variables
- `add_contrast(name, **kwargs)` - Add contrast to test
- `add_ftest(name, contrasts)` - Add F-test combining multiple t-contrasts (by name or 1-based index)
- `validate(derivatives_dir=None, file_pattern=None, drop_missing=True)` - Validate subjects
- `build_design_matrix()` - Build design matrix (called automatically by save())
- `build_contrast_matrix()` - Build contrast matrix (called automatically by save())
- `build_ftest_matrix()` - Build F-test specification matrix
- `save(design_mat, design_con, design_fts=None, contrast_names=None, summary=None)` - Save files (`.fts` auto-written when F-tests defined)
- `summary()` - Print design summary
- `write_description(output_path)` - Write human-readable design description
- `group_counts()` - Subjects per level of each factor, `{factor: {level: n}}` (also in the JSON summary)

### `SubjectValidator`

Validates subjects against imaging data.

**Methods:**
- `find_available_subjects()` - Find subjects with imaging data
- `validate(participants_df, warn_missing=True, drop_missing=False)` - Validate DataFrame
- `get_matched_subjects(participants_df)` - Get list of matched subjects

## Output Files

### design.mat

FSL-format design matrix (tab-separated text):
```
1.000000  -12.345678  1.000000  1.000000
1.000000  5.432109    -1.000000  1.000000
...
```

### design.con

FSL-format contrast matrix (tab-separated text):
```
0.000000  1.000000  0.000000  0.000000
0.000000  -1.000000  0.000000  0.000000
...
```

### contrast_names.txt

Human-readable contrast names (optional):
```
age_positive
age_negative
patient_vs_control
```

### design.fts

FSL-format F-test specification (only written when F-tests are defined):
```
/NumWaves 3
/NumContrasts 1
/Matrix
1 1 1
```

### design_summary.json

Complete design specification (optional):
```json
{
  "n_subjects": 23,
  "n_predictors": 4,
  "n_contrasts": 3,
  "n_ftests": 1,
  "columns": ["Intercept", "age", "sex_1", "group_1"],
  "contrasts": ["age_positive", "age_negative", "patient_vs_control"],
  "ftests": [{"name": "omnibus", "contrasts": ["age_positive", "age_negative"]}],
  "group_counts": {"sex": {"1": 12, "2": 11}, "group": {"control": 12, "patient": 11}},
  ...
}
```

`group_counts` gives the number of subjects at each level of each factor,
`{factor: {level: n}}`, counted exactly as the "Group breakdown" in
`write_description()`. Levels are JSON keys, so they are written as text
(`"1"`, not `1`). Designs with more than one factor also get
`group_counts_crossed`, one entry per combination of levels:
`[{"levels": {"group": "control", "sex": "1"}, "n": 6}, ...]`. With each factor's
`reference` (in `factors`), this is what a downstream tool needs for a power
calculation: the n in each group and which group is the baseline. neuroaider
itself computes no power or effect sizes.

## Interaction Terms

Add interaction terms between any two variables:

```python
helper = DesignHelper('participants.csv')
helper.add_covariate('dose', mean_center=True)
helper.add_categorical('PND', coding='effect', reference='P30')
helper.add_categorical('sex', coding='effect', reference='F')

# Add dose × PND interaction
helper.add_interaction('dose', 'PND')

# Build and inspect
helper.build_design_matrix()
print(helper.design_column_names)
# ['Intercept', 'dose', 'PND_P60', 'PND_P90', 'sex_M', 'dose×PND_P60', 'dose×PND_P90']

# Contrasts for interaction
helper.add_contrast('int_P60_pos', interaction='dose×PND', level='P60', direction='+')
helper.add_contrast('int_P90_neg', interaction='dose×PND', level='P90', direction='-')
```

**Supported interaction types:**
- **Covariate × Factor**: One column per non-reference factor level (most common)
- **Covariate × Covariate**: Single product column
- **Factor × Factor**: Product of all non-reference level pairs

## F-tests

F-tests combine multiple t-contrasts into a single multi-df test. This is essential for:
- **Omnibus tests**: Does dose have *any* effect? (testing linear + quadratic + cubic simultaneously)
- **Deviation-from-linearity**: Is the dose-response non-monotonic? (testing quadratic + cubic)
- **Multi-level factor effects**: Does group differ across any contrast?

### Basic F-test

```python
helper = DesignHelper('participants.csv')
helper.add_covariate('age', mean_center=True)
helper.add_categorical('group', coding='effect', reference='control')

helper.add_contrast('age_pos', covariate='age', direction='+')
helper.add_contrast('age_neg', covariate='age', direction='-')
helper.add_contrast('group_effect', factor='group', level='patient')

# F-test combining age contrasts
helper.add_ftest('age_omnibus', ['age_pos', 'age_neg'])

# Save — automatically writes design.fts alongside .mat and .con
helper.save('design.mat', 'design.con')
```

### Polynomial Dose-Response with F-tests

A common use case is testing for non-monotonic dose-response relationships using orthogonal polynomial contrasts:

```python
helper = DesignHelper(data, add_intercept=False)
helper.add_categorical('dose', coding='dummy')  # levels: C, H, L, M
helper.build_design_matrix()

# Orthogonal polynomial contrasts (computed from actual dose values)
helper.add_contrast('linear_pos', vector=[...])
helper.add_contrast('linear_neg', vector=[...])
helper.add_contrast('quadratic_pos', vector=[...])
helper.add_contrast('quadratic_neg', vector=[...])
helper.add_contrast('cubic_pos', vector=[...])
helper.add_contrast('cubic_neg', vector=[...])

# F-tests for different hypotheses
helper.add_ftest('omnibus_dose',
    ['linear_pos', 'linear_neg', 'quadratic_pos', 'quadratic_neg',
     'cubic_pos', 'cubic_neg'])                    # Any dose effect (3 df)

helper.add_ftest('deviation_from_linearity',
    ['quadratic_pos', 'quadratic_neg',
     'cubic_pos', 'cubic_neg'])                    # Non-monotonic response (2 df)

helper.add_ftest('linear_only',
    ['linear_pos', 'linear_neg'])                  # Pure linear trend (1 df)

helper.save('design.mat', 'design.con')  # writes design.fts automatically
```

### Referencing Contrasts by Index

F-tests can reference contrasts by name (str) or by 1-based index (int), matching FSL convention:

```python
# By 1-based index
helper.add_ftest('first_two', [1, 2])

# Mixed
helper.add_ftest('mixed', ['linear_pos', 4, 5, 'cubic_neg'])
```

### Output: design.fts

The `.fts` file is a binary inclusion matrix (n_ftests × n_contrasts):
```
/NumWaves 6
/NumContrasts 3
/Matrix
1 1 1 1 1 1
0 0 1 1 1 1
1 1 0 0 0 0
```

Each row is an F-test; each column corresponds to a t-contrast in the `.con` file. A `1` includes that contrast in the F-test.

## Study Design Examples

### 1. Simple two-group comparison with covariate

```python
helper = DesignHelper('participants.csv')
helper.add_covariate('age', mean_center=True)
helper.add_categorical('group', coding='effect', reference='control')
```

**Design matrix:**
```
          Intercept  age    group_patient
Subject1:    1.0    -5.2       1.0        (patient)
Subject2:    1.0     3.1      -1.0        (control)
Subject3:    1.0    -2.1       1.0        (patient)
```

**Contrasts:**
- `age_positive`: `[0, 1, 0]`
- `patient_vs_control`: `[0, 0, 1]`

### 2. Dose-response with sex covariate (per-timepoint design)

```python
helper = DesignHelper('participants.csv')
helper.add_covariate('dose', mean_center=True)       # 0, 1, 2, 3
helper.add_categorical('sex', coding='effect', reference='F')
```

**Design matrix:**
```
          Intercept  dose   sex_M
Subject1:    1.0    -1.5    1.0    (male, dose=0)
Subject2:    1.0    -0.5   -1.0    (female, dose=1)
Subject3:    1.0     0.5    1.0    (male, dose=2)
Subject4:    1.0     1.5   -1.0    (female, dose=3)
```

**Contrasts:**
- `dose_positive`: `[0, 1, 0]` — higher dose → higher metric
- `dose_negative`: `[0, -1, 0]` — higher dose → lower metric

### 3. Multi-factor with interaction (pooled across timepoints)

```python
helper = DesignHelper('participants.csv')
helper.add_covariate('dose', mean_center=True)
helper.add_categorical('PND', coding='effect', reference='P30')
helper.add_categorical('sex', coding='effect', reference='F')
helper.add_interaction('dose', 'PND')
```

**Design matrix:**
```
          Intercept  dose  PND_P60  PND_P90  sex_M  dose×PND_P60  dose×PND_P90
Subject1:    1.0    -1.5    -1.0    -1.0     1.0       1.5           1.5      (P30, male)
Subject2:    1.0     0.5     1.0    -1.0    -1.0       0.5          -0.5      (P60, female)
Subject3:    1.0     1.5    -1.0     1.0     1.0      -1.5           1.5      (P90, male)
```

**Contrasts:**
- `dose_positive`: `[0, 1, 0, 0, 0, 0, 0]` — main effect of dose
- `interaction_P60_pos`: `[0, 0, 0, 0, 0, 1, 0]` — dose effect stronger at P60 vs P30
- `interaction_P90_pos`: `[0, 0, 0, 0, 0, 0, 1]` — dose effect stronger at P90 vs P30

## Tips and Best Practices

1. **Always mean-center continuous covariates** when including categorical variables or interactions
2. **Use effect coding** for balanced designs (equal group sizes)
3. **Use dummy coding** for unbalanced designs or when you have a clear reference group
4. **Validate subjects** before running analysis to avoid mismatches
5. **Check the summary** before saving to verify your design
6. **Save the summary JSON** for reproducibility and documentation

## Integration with neurovrai

neuroaider is designed to work seamlessly with neurovrai analysis workflows:

```python
from neuroaider import DesignHelper
from neurovrai.analysis.anat.vbm_workflow import run_vbm_analysis

# Create design with neuroaider
helper = DesignHelper('participants.tsv')
helper.add_covariate('age', mean_center=True)
helper.add_categorical('group', coding='effect')
helper.add_contrast('age_positive', covariate='age', direction='+')
helper.add_contrast('group_patient_vs_control', factor='group', level='1')

helper.validate(file_pattern='/study/vbm/subjects/*_GM_mni_smooth.nii.gz')
helper.save('design.mat', 'design.con')

# Run VBM with external design
run_vbm_analysis(
    vbm_dir='/study/vbm',
    design_mat='design.mat',
    design_con='design.con',
    n_permutations=5000
)
```

## Future Plans

- CLI tool for interactive design creation
- Visualization of design matrix (heatmap)
- Support for SPM format export
- Design efficiency calculations

## License

Apache License 2.0 - see [LICENSE](LICENSE) for details.
