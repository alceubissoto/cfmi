import os.path

from imp_cfm.data.fetch_uci import DATASETS, dataset_loader

miss_percents = [25]
miss_p_obs = [0.3]
miss_sample_columns = 'True'

path_template = 'configs/uci/marlogmis{}/icfm_resnet_targcond_{}.yaml'
template_path = 'configs/uci/templates/icfm_marlogmiss_resnet_targcond_template.yaml'
for dataset in DATASETS:
    for miss_percent, miss_p_obs_i in zip(miss_percents, miss_p_obs):
        with open(template_path, "r") as file1:
            config = file1.read()
            # Replace dataset name
            config = config.replace('{dataset}', f'{dataset}')

            # Set miss fractions
            miss_fraction = miss_percent / 100
            config = config.replace('{miss_percent}', f'{miss_percent}')
            config = config.replace('{miss_fraction}', f'{miss_fraction}')

            config = config.replace('{miss_p_obs}', f'{miss_p_obs_i}')
            config = config.replace('{miss_sample_columns}', f'{miss_sample_columns}')

            # Get data dimensions
            data, targets, bin_x, cat_x, int_x, target_type = dataset_loader('./data/uci/', f'{dataset}')
            data_dim = data.shape[-1]
            num_datapoints = data.shape[0]

            # Set data-dim
            config = config.replace('{data_dim}', f'{data_dim}')
            time_emb_dim = 128
            time_proj_dim = data_dim
            config = config.replace('{time_emb_dim}', f'{time_emb_dim}')
            config = config.replace('{time_proj_dim}', f'{time_proj_dim}')
            config = config.replace('{net_input_dim}', f'{data_dim*3+time_proj_dim+1}') # +1 for the target

            # Set batch-size
            # if num_datapoints > 256:
            #     batch_size = 128
            # else:
            #     batch_size = int(2**np.floor(2/num_datapoints))
            batch_size=64
            config = config.replace('{batch_size}', f'{batch_size}')

            path = path_template.format(miss_percent, dataset)
            if not os.path.exists(os.path.dirname(path)):
                os.makedirs(os.path.dirname(path))
            with open(path, "w") as file2:
                file2.write(config)
