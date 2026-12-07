GaitNDD — integrated experiment with approximate inverted-pendulum features

Input: local dataset directory: C:\Users\Микаэль\Desktop\walk_nir_final\gait-data
The script does not download the GaitNDD dataset. When TabPFN is enabled, the
TabPFN package may download pretrained model weights on its first fit.

Common classification cohort: 62 participants.
Class counts:
class
healthy       16
als           12
huntington    19
parkinson     15

Completed feature sets:
                    feature_set  n_subjects  n_features  macro_f1  balanced_accuracy
                      gait_only          62          15  0.630295           0.632237
                   tsfresh_only          62          56  0.588666           0.584594
     gait_pendulum_plus_tsfresh          62          85  0.588369           0.586404
          anthropometry_control          62           6  0.587651           0.608498
gait_plus_anthropometry_control          62          21  0.586320           0.592763
              gait_plus_tsfresh          62          71  0.577850           0.584046
             gait_plus_pendulum          62          29  0.574583           0.586787
                  pendulum_only          62          14  0.568193           0.577796

TSFRESH status: completed
TabPFN status: available (version 10.3.0)
TabPFN is an optional candidate in the nested inner-CV model-family selector for
anthropometry_control, gait_only, gait_plus_anthropometry_control, gait_plus_pendulum, pendulum_only. It is not used for tsfresh feature sets.
The classifier receives non-standardized features after median imputation; this
matches the original v2 setup. The first fit may download pretrained weights and
may require acceptance of the model-weight license. For headless environments,
set TABPFN_TOKEN outside the script (for example, in the PyCharm run configuration).
No API token is stored in this script. Check the model-weight license for the
intended use before running TabPFN.

Important physical-model limits:
- pendulum angle is prescribed, not measured;
- COM height is approximated as 0.53 * body height;
- FSR is normalized separately per foot and is not force-calibrated;
- double support is not represented as a two-contact dynamical phase;
- support moment is model inverse dynamics, not a measured joint moment;
- energy values are model-based estimates.

The classification unit is one row per participant. Outer and inner folds use
StratifiedGroupKFold with subject_id groups. OOF metrics are the performance
estimates; final_*.joblib models are refit on all participants and their training
scores must not be reported as independent generalization results.

CNN preparation:
cycle_windows_for_cnn.npz contains windows [N, 2, 128] with
record-level robust-z normalized FSR channels. The CNN is not trained in this script.
