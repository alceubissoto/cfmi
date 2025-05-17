import os
import os.path

from imp_cfm.data.fetch_uci import DATASETS

target_path_template = f'configs/uci/imputation/marlogmis{{}}/icfm_euler_resnet_last_targcond_{{}}.yaml'
template_path = f'configs/uci/templates/imputers/icfm_euler_marlogmiss_resnet_targcond_template.yaml'
model = 'icfm_resnet_targcond'

per_imputation_batch_size = 1000
per_imputation_backend = 'online'

miss_percents = [25]
miss_p_obs = [0.3]
miss_sample_columns = 'True'

num_imputations = 5

for dataset in DATASETS:
    for miss_percent, miss_p_obs_i in zip(miss_percents, miss_p_obs):
        with open(template_path, "r") as template:
            config = template.read()
            config = config.replace('{dataset}', f'{dataset}')
            config = config.replace('{num_imputations}', f'{num_imputations}')

            cfm_model_path = f'logs/uci_{dataset}/marlogmis{miss_percent}/{model}/seed_m{{}}_d{{}}/lightning_logs/version_{{}}/checkpoints/last.ckpt'
            config = config.replace('{cfm_model_path}', f'{cfm_model_path}')
            cfm_load_best = 'False'
            config = config.replace('{cfm_load_best}', f'{cfm_load_best}')

            # Set miss fractions
            miss_fraction = miss_percent / 100
            config = config.replace('{miss_percent}', f'{miss_percent}')
            config = config.replace('{miss_fraction}', f'{miss_fraction}')

            config = config.replace('{miss_p_obs}', f'{miss_p_obs_i}')
            config = config.replace('{miss_sample_columns}', f'{miss_sample_columns}')

            config = config.replace('{per_imputation_batch_size}', f'{per_imputation_batch_size}')

            config = config.replace('{per_imputation_backend}', f'{per_imputation_backend}')

        target_path = target_path_template.format(miss_percent, dataset)
        if not (os.path.exists(os.path.dirname(target_path))):
            os.makedirs(os.path.dirname(target_path))
        with open(target_path, "w") as file2:
                file2.write(config)
