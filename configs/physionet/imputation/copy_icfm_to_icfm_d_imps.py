import os
import os.path

from_configs = [
    'icfm_fold0.yaml',
    'icfm_fold1.yaml',
    'icfm_fold2.yaml',
    'icfm_fold3.yaml',
    'icfm_fold4.yaml',
]

to_configs = [
    'icfm_d03_fold0.yaml',
    'icfm_d03_fold1.yaml',
    'icfm_d03_fold2.yaml',
    'icfm_d03_fold3.yaml',
    'icfm_d03_fold4.yaml',
]

subdirs = [
    'train_epochs/2',
    'train_epochs/5',
    'train_epochs/25',
    'train_epochs/50',
    'train_epochs/100',
]

miss = ['umis10', 'umis50', 'umis90']
for m in miss:
    path = f'./configs/physionet/imputation/{m}'

    for from_config, to_config in zip(from_configs, to_configs):
        from_path = os.path.join(path, from_config)
        to_path = os.path.join(path, to_config)
        with open(from_path, 'r') as f:
            lines = f.readlines()
        with open(to_path, 'w') as f:
            for line in lines:
                if 'experiment_subdir_base: logs/physionet/' in line:
                    line_split = line.split('icfm')
                    line = line_split[0] + 'icfm_d03' + line_split[1]
                if 'cfm_model_path: logs/physionet/' in line:
                    line_split = line.split('icfm')
                    line = line_split[0] + 'icfm_d03' + line_split[1]
                if 'is_linear: False' in line:
                    f.write(line.split('is_linear: False')[0]+'dropout: 0.3\n')
                f.write(line)

        for subdir in subdirs:
            from_path = os.path.join(path, subdir, from_config)
            to_path = os.path.join(path, subdir, to_config)
            with open(from_path, 'r') as f:
                lines = f.readlines()
            with open(to_path, 'w') as f:
                for line in lines:
                    if 'experiment_subdir_base: logs/physionet/' in line:
                        line_split = line.split('icfm')
                        line = line_split[0] + 'icfm_d03' + line_split[1]
                    if 'cfm_model_path: logs/physionet/' in line:
                        line_split = line.split('icfm')
                        line = line_split[0] + 'icfm_d03' + line_split[1]
                    if 'is_linear: False' in line:
                        f.write(line.split('is_linear: False')[0]+'dropout: 0.3\n')
                    f.write(line)


