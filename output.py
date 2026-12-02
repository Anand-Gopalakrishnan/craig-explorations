##############################################################################################
##############################################################################################
##############################################################################################

import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import itertools

import model_training

##############################################################################################
##############################################################################################
##############################################################################################

RED = '#DC267F'
YELLOW = '#FFB000'
BLUE = '#648FFF'

##############################################################################################
##############################################################################################
##############################################################################################


def get_results():
    '''
    Conduct the extended part of the investigation:
    A single trials of model training for each setting 'all', 'random' and 'craig',
    using each subset size of interest.
    '''

    # Set up the parameters (primary results)
    dataset = 'fashion_mnist'
    batch_size = 32
    subset_sizes = [0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]
    epochs = 50
    learn_rate = 1e-2
    weight_decay = 1e-4
    runs_per = 10
    runs = len(subset_sizes) * runs_per
    save_folder = 'fashion_results'

    model_training.collect_data(dataset=dataset, batch_size=batch_size, subset_size=subset_sizes*runs_per,
                                epochs=epochs, learn_rate=learn_rate, weight_decay=weight_decay,
                                setting='craig', to_collect=['test_loss', 'accuracy', 'epoch_duration', 
                                                             'class_accuracies', 'fpr', 'fnr'],
                                runs=runs,
                                save_files=[f'{save_folder}/craig_{(subset_sizes*runs_per)[i]}_{i // len(subset_sizes) + 8}' 
                                            for i in range(runs)])

    model_training.collect_data(dataset=dataset, batch_size=batch_size, subset_size=subset_sizes*runs_per,
                                epochs=epochs, learn_rate=learn_rate, weight_decay=weight_decay,
                                setting='random', to_collect=['test_loss', 'accuracy', 'epoch_duration', 
                                                                'class_accuracies', 'fpr', 'fnr'],
                                runs=runs,
                                save_files=[f'{save_folder}/random_{(subset_sizes*runs_per)[i]}_{i // len(subset_sizes) + 8}' 
                                            for i in range(runs)])

    model_training.collect_data(dataset=dataset, batch_size=batch_size, subset_size=1.0,
                                epochs=epochs, learn_rate=learn_rate, weight_decay=weight_decay,
                                setting='all', to_collect=['test_loss', 'accuracy', 'epoch_duration', 
                                                            'class_accuracies', 'fpr', 'fnr'],
                                runs=runs_per,
                                save_files=[f'{save_folder}/all_{i // len(subset_sizes) + 1}' 
                                            for i in range(runs)])



##############################################################################################
##############################################################################################
##############################################################################################


def load_data(folder, subset_sizes, runs):
    '''
    Load in the data from the primary part of this investigation.

    Parameters
    - subset_sizes: list[float], the set of subset sizes for which the data should be loaded in

    Returns
    - all_data_raw: dict, contains all collected data for the 'all' setting
    - random_data_raw: dict, contains all collected data for the 'random' setting
    - craig_data_raw: dict, contains all collected data for the 'craig' setting

    Notes
    - Assumes that the data is coming from the way get_mnist_results saves the files
    '''

    all_data_raw = {
        'test_loss': None,
        'accuracy': None,
        'class_accuracies': None,
        'fpr': None,
        'fnr': None,
        'epoch_duration': None
    }

    random_data_raw = {
        'test_loss': None,
        'accuracy': None,
        'class_accuracies': None,
        'fpr': None,
        'fnr': None,
        'epoch_duration': None
    }

    craig_data_raw = {
        'test_loss': None,
        'accuracy': None,
        'class_accuracies': None,
        'fpr': None,
        'fnr': None,
        'epoch_duration': None
    }


    # Extract the data from the `folder` and collect them into the above dictionaries
    for subset_size, i in itertools.product(subset_sizes, range(runs)):

        # Load the data files (random / craig)
        random_data = np.load(f'{folder}/random_{subset_size}_{i}.npz')
        craig_data = np.load(f'{folder}/craig_{subset_size}_{i}.npz')

        # Loop for `random data`:
        for item in random_data.files:
            if isinstance(random_data_raw[item], list):
                random_data_raw[item].append( (subset_size, random_data[item]) )
            else:
                random_data_raw[item] = [ (subset_size, random_data[item]) ]

        # Loop for `CRAIG data`:
        for item in craig_data.files:
            if isinstance(craig_data_raw[item], list):
                craig_data_raw[item].append( (subset_size, craig_data[item]) )
            else:
                craig_data_raw[item] = [ (subset_size, craig_data[item]) ]


    # Loop for the `all data`:
    for i in range(runs):
        all_data = np.load(f'{folder}/all_{i}.npz')
        for item in all_data.files:
            if isinstance(all_data_raw[item], list):
                all_data_raw[item].append(all_data[item])
            else:
                all_data_raw[item] = [all_data[item]]


    # Minor re-bracketing of lists in order to make them more usable later
    for key, _ in all_data_raw.items(): # note: same keys for all three dictionaries
        all_data_raw[key] = np.array(all_data_raw[key])

        # `key` gives which metric to consider;
        # `i` indexes over the subset-sizes; and `j` indexes over the runs
        random_data_raw[key] = [( subset_sizes[i],
                                np.array([random_data_raw[key][j][1] for j in range(runs*i, runs*(i+1))])
                                )
                                for i in range(len(subset_sizes))]
        
        # `key` gives which metric to consider;
        # `i` indexes over the subset-sizes; and `j` indexes over the runs
        craig_data_raw[key] = [( subset_sizes[i],
                                np.array([craig_data_raw[key][j][1] for j in range(runs*i, runs*(i+1))])
                                )
                                for i in range(len(subset_sizes))]


    return all_data_raw, random_data_raw, craig_data_raw




def generate_stats(mode, raw_data, subset_sizes):
    '''
    Compute and return the desired statistic (sample mean/variance/std. deviation) across the runs.

    Parameters
    - mode: str, one of ['mean', 'var', 'std'], the statistic that needs to be computed
    - raw_data: tuple[dict], raw data provided in the order (all, random, craig)

    Returns
    - all_data: dict, having computed the desired statistic for the 'all data'
    - random_data: dict, having computed the desired statistic for the 'random subsets'
    - craig_data: dict, having computed the desired statistic for the 'CRAIG subsets'
    '''

    all_data = {}
    random_data = {}
    craig_data = {}
    
    for key, _ in raw_data[0].items(): # note: same keys for all three dictionaries
        # Case: statistic we want is `mean`
        if mode == 'mean':
            all_data[key] = np.mean(raw_data[0][key], axis=0)
            random_data[key] = [(subset_sizes[i], np.mean(raw_data[1][key][i][1], axis=0)) 
                                for i in range(len(subset_sizes))]
            
            craig_data[key] = [(subset_sizes[i], np.mean(raw_data[2][key][i][1], axis=0)) 
                                for i in range(len(subset_sizes))]


        # Case: statistic we want is `var` (sample variance)
        elif mode == 'var':
            all_data[key] = np.var(raw_data[0][key], axis=0, ddof=1)
            random_data[key] = [(subset_sizes[i], np.var(raw_data[1][key][i][1], axis=0, ddof=1)) 
                                for i in range(len(subset_sizes))]
            
            craig_data[key] = [(subset_sizes[i], np.var(raw_data[2][key][i][1], axis=0, ddof=1)) 
                                for i in range(len(subset_sizes))]


        # Case: statistic we want is `std` (sample standard deviation)
        elif mode == 'std':
            all_data[key] = np.std(raw_data[0][key], axis=0, ddof=1)
            random_data[key] = [(subset_sizes[i], np.std(raw_data[1][key][i][1], axis=0, ddof=1)) 
                                for i in range(len(subset_sizes))]
            
            craig_data[key] = [(subset_sizes[i], np.std(raw_data[2][key][i][1], axis=0, ddof=1)) 
                                for i in range(len(subset_sizes))]

    return all_data, random_data, craig_data



##############################################################################################
##############################################################################################
##############################################################################################


def generate_graphs(folder, dependent, independent='subset_size',
                    epoch_number=50, class_number=0, subset_size=0.4,
                    save_file=None, conduct_t_test=False, significance=0.05,
                    alternative='two-sided'):
    '''
    Generates graphs for the extended set of collected data (changing subset-sizes)

    Parameters
    - dependent: str, one of ['test_loss', 'accuracy', 'epoch_duration', 
                                'class_accuracies', 'fpr', 'fnr']; the dependent (y) variable
    - independent: str, one of ['classes', 'epochs', 'subset_size']; the independent (x) variable

    - epoch_number: int, from 1-15; (optional) the epoch number, if this is a control variable
    - class_number: int, from 0-9; (optional) the class number, if this is a control variable
    - subset_size: float; (optional) the subset size, if this is a control variable

    - save_file: str, (optional) the file to which the graph should be saved
        - if given as None, displays the graph

    - conduct_t_test: bool, whether a supplementary paired t-test should be conducted to
                            compare the 'CRAIG subsets' and 'all data' settings
    - significance: float, significance level for the t-test
    - alternative: str, one of ['lesser', 'greater', 'two-sided'];
                    type of alternative for the paired t-test

    Notes
    - Assumes that the data is coming from the way get_results saves the files 
    '''
    
    # Load in the data
    N = 10
    all_subset_sizes = [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]
    all_raw, random_raw, craig_raw = load_data(folder, all_subset_sizes, runs = N)
    all_mean, random_mean, craig_mean = generate_stats('mean', (all_raw, random_raw, craig_raw),
                                                       all_subset_sizes)
    all_std, random_std, craig_std = generate_stats('std', (all_raw, random_raw, craig_raw),
                                                    all_subset_sizes)


    # Set up the independent variable (control variables already set up)
    if independent == 'classes':
        X = np.arange(10)
        subset_size = all_subset_sizes.index(subset_size) if subset_size in all_subset_sizes else 2
    elif independent == 'epochs':
        X = np.arange(50) + np.ones(50)
        subset_size = all_subset_sizes.index(subset_size) if subset_size in all_subset_sizes else 2
    else:
        # The independent variable is 'subsets'
        X = np.array(all_subset_sizes)


    # Set up the dependent variable for each setting, as well as the graph labels and title
    xlabel = independent.capitalize().replace('_', ' ')

    if dependent in ['fnr', 'fpr']:
        ylabel = dependent.upper().replace('_', ' ')
        unit = ''
    else:
        ylabel = dependent.capitalize().replace('_', ' ')
        unit = ' (seconds)' if dependent == 'epoch_duration' else ''

    title = f'Graph of {ylabel} vs. {xlabel} for '


    if dependent in ['class_accuracies', 'fpr', 'fnr']:
        if independent == 'classes':
            Y_all = all_mean[dependent][epoch_number-1, :]
            Y_random = random_mean[dependent][subset_size][1][epoch_number-1, :]
            Y_craig = craig_mean[dependent][subset_size][1][epoch_number-1, :]

            Y_all_std = all_std[dependent][epoch_number-1, :]
            Y_random_std = random_std[dependent][subset_size][1][epoch_number-1, :]
            Y_craig_std = craig_std[dependent][subset_size][1][epoch_number-1, :]

            control_vars = f'subset size {all_subset_sizes[subset_size]}, epoch {epoch_number}'

        elif independent == 'epochs':
            Y_all = all_mean[dependent][:, class_number]
            Y_random = random_mean[dependent][subset_size][1][:, class_number]
            Y_craig = craig_mean[dependent][subset_size][1][:, class_number]

            Y_all_std = all_std[dependent][:, class_number]
            Y_random_std = random_std[dependent][subset_size][1][:, class_number]
            Y_craig_std = craig_std[dependent][subset_size][1][:, class_number]

            control_vars = f'subset size {all_subset_sizes[subset_size]}, class {class_number}'

        else:
            # The independent variable is 'subset_size'
            Y_all = all_mean[dependent][epoch_number-1, class_number] * np.ones_like(X)
            Y_random = [item[1][epoch_number-1, class_number] for item in random_mean[dependent]]
            Y_craig = [item[1][epoch_number-1, class_number] for item in craig_mean[dependent]]

            Y_all_std = all_std[dependent][epoch_number-1, class_number] * np.ones_like(X)
            Y_random_std = [item[1][epoch_number-1, class_number] for item in random_std[dependent]]
            Y_craig_std = [item[1][epoch_number-1, class_number] for item in craig_std[dependent]]

            control_vars = f'epoch {epoch_number}, class {class_number}'

    else:
        # The dependent variable is 'test_loss', 'accuracy' or 'epoch_duration'

        if independent in ['classes', 'epochs']:
            Y_all = all_mean[dependent]
            Y_random = random_mean[dependent][subset_size][1]
            Y_craig = craig_mean[dependent][subset_size][1]

            Y_all_std = all_std[dependent]
            Y_random_std = random_std[dependent][subset_size][1]
            Y_craig_std = craig_std[dependent][subset_size][1]

            control_vars = f'epoch {epoch_number}' if independent != 'epochs' else f'subset size {all_subset_sizes[subset_size]}'

        else:
            # The independent variable is 'subset_size'
            Y_all = all_mean[dependent][epoch_number-1] * np.ones_like(X)
            Y_random = [item[1][epoch_number-1] for item in random_mean[dependent]]
            Y_craig = [item[1][epoch_number-1] for item in craig_mean[dependent]]

            Y_all_std = all_std[dependent][epoch_number-1] * np.ones_like(X)
            Y_random_std = [item[1][epoch_number-1] for item in random_std[dependent]]
            Y_craig_std = [item[1][epoch_number-1] for item in craig_std[dependent]]

            control_vars = f'epoch {epoch_number}'


    title += control_vars

    # Necessary z-quantile for 99% central confidence interval using CLT
    z_quantile = stats.norm.interval(0.99)[1]

    # Plot the required graph
    _, ax = plt.subplots()

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel+unit, fontsize=12)
    ax.set_title(title, fontsize=16)


    if independent == 'classes':
        # Discrete independent variable, so plot grouped bar chart
        ind = np.arange(len(Y_all)) # positions of bars
        width = 0.25 # width of bars

        ax.bar(ind - width, Y_all, width,
               yerr = z_quantile * np.array(Y_all_std) / np.sqrt(N),
               color = RED, capsize=2, label='All data')

        ax.bar(ind, Y_random, width,
               yerr = z_quantile * np.array(Y_random_std) / np.sqrt(N),
               color = YELLOW, capsize=2, label='Random subsets')

        ax.bar(ind + width, Y_craig, width,
               yerr = z_quantile * np.array(Y_craig_std) / np.sqrt(N),
               color = BLUE, capsize=2, label='CRAIG subsets')

        ax.set_xticks(ind)
        ax.set_xticklabels(ind)   


    elif independent == 'epochs':
        ax.plot(X, Y_all,
                color = RED, marker='o', linestyle='-', markersize=2,
                label='All data')
        ax.plot(X, Y_all + z_quantile * Y_all_std / np.sqrt(N),
                color = RED, linestyle='--', alpha=0.5)
        ax.plot(X, Y_all - z_quantile * Y_all_std / np.sqrt(N),
                color = RED, linestyle='--', alpha=0.5)


        ax.plot(X, Y_random,
                color = YELLOW, marker='o', linestyle='-', markersize=2,
                label='Random subsets')
        ax.plot(X, Y_random + z_quantile * Y_random_std / np.sqrt(N),
                color = YELLOW, linestyle='--', alpha=0.5)
        ax.plot(X, Y_random - z_quantile * Y_random_std / np.sqrt(N),
                color = YELLOW, linestyle='--', alpha=0.5)


        ax.plot(X, Y_craig,
                color = BLUE, marker='o', linestyle='-', markersize=2,
                label='CRAIG subsets')
        ax.plot(X, Y_craig + z_quantile * Y_craig_std / np.sqrt(N),
                color = BLUE, linestyle='--', alpha=0.5)
        ax.plot(X, Y_craig - z_quantile * Y_craig_std / np.sqrt(N),
                color = BLUE, linestyle='--', alpha=0.5)


    # independent == 'subset_size'
    else:
        ax.errorbar(X, Y_all,
                    yerr = z_quantile * Y_all_std / np.sqrt(N),
                    color = RED, linestyle='--', markersize=0, capsize=2,
                    label='All data')

        ax.errorbar(X, Y_random,
                    yerr = z_quantile * np.array(Y_random_std) / np.sqrt(N),
                    color = YELLOW, marker='o', linestyle='-', markersize=4, capsize=2,
                    label='Random subsets')

        ax.errorbar(X, Y_craig,
                    yerr = z_quantile * np.array(Y_craig_std) / np.sqrt(N),
                    color = BLUE, marker='o', linestyle='-', markersize=4, capsize=2,
                    label='CRAIG subsets')

    ax.legend()
    
    if save_file != None:
        plt.savefig(save_file)
        plt.close()
    else:
        plt.show()

    
    # Conduct a series of two-sample t-test comparing CRAIG subsets (set X) and all data (set Y)
    # with a one-sided alternative
    if conduct_t_test:
        print('----------------------------------------------------')
        print(f'Two-sample t-test at {significance*100}% significance with {alternative} alternative')
        print(f'comparing CRAIG subsets to all training data.')
        print(f'Dependent: {dependent}, independent: {independent}, epoch: {epoch_number}, class: {class_number}')

        x_bar = np.array(Y_craig)
        y_bar = np.array(Y_all)
        n = m = N # here, 10 trials

        sx2 = np.array(Y_craig_std)**2
        sy2 = np.array(Y_all_std)**2

        sp2 = ((n-1)*sx2 + (m-1)*sy2) / (m+n-2)

        t = (x_bar - y_bar) / np.sqrt(sp2 * (1/m + 1/n))

        if alternative == 'lesser':
            t_quantile = stats.t.interval(1 - (significance * 2), df=m+n-2)[0] * np.ones_like(t)
            print(t < t_quantile)
        elif alternative == 'greater':
            t_quantile = stats.t.interval(1 - (significance * 2), df=m+n-2)[1] * np.ones_like(t)
            print(t > t_quantile)
        else:
            # 'two-sided' alternative hypothesis
            t_quantile = stats.t.interval(1 - significance, df=m+n-2)[1] * np.ones_like(t)
            print(np.logical_and(t < -1*t_quantile, t > t_quantile))



##############################################################################################
##############################################################################################
##############################################################################################

def main():
    '''
    Main run loop.

    Notes
    - Uncomment as needed to run sections of the code rather than all at once.
    '''

    #get_results()


    # Generate various graphs for the MNIST results:
    generate_graphs('mnist_results', 'test_loss', independent='epochs', subset_size=0.3,
                    save_file='mnist_graphs/mnist_test_loss_epochs')
    generate_graphs('mnist_results', 'accuracy', independent='epochs', subset_size=0.3,
                    save_file='mnist_graphs/mnist_accuracy_epochs')
    generate_graphs('mnist_results', 'epoch_duration', independent='epochs', subset_size=0.3,
                    save_file='mnist_graphs/mnist_epoch_duration_epochs')


    generate_graphs('mnist_results', 'test_loss', independent='subset_size', epoch_number=50,
                    save_file='mnist_graphs/mnist_test_loss_subsets')
    generate_graphs('mnist_results', 'accuracy', independent='subset_size', epoch_number=50,
                    save_file='mnist_graphs/mnist_accuracy_subsets')
    generate_graphs('mnist_results', 'epoch_duration', independent='subset_size', epoch_number=50,
                    save_file='mnist_graphs/mnist_epoch_duration_subsets')



    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=0, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_0_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=1, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_1_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=2, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_2_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=3, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_3_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=4, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_4_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=5, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_5_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=6, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_6_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=7, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_7_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=8, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_8_50_subsets')
    generate_graphs('mnist_results', 'fnr', independent='subset_size', class_number=9, epoch_number=50,
                    save_file='mnist_graphs/mnist_fnr_9_50_subsets')

    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=0, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_0_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=1, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_1_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=2, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_2_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=3, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_3_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=4, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_4_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=5, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_5_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=6, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_6_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=7, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_7_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=8, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_8_50_subsets')
    generate_graphs('mnist_results', 'fpr', independent='subset_size', class_number=9, epoch_number=50,
                    save_file='mnist_graphs/mnist_fpr_9_50_subsets')
    


    generate_graphs('mnist_results', 'fnr', independent='classes', epoch_number=15, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_15_classes')
    generate_graphs('mnist_results', 'fnr', independent='classes', epoch_number=50, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_50_classes')

    generate_graphs('mnist_results', 'fpr', independent='classes', epoch_number=15, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_15_classes')
    generate_graphs('mnist_results', 'fpr', independent='classes', epoch_number=50, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_50_classes')


    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=0, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_0_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=1, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_1_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=2, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_2_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=3, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_3_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=4, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_4_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=5, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_5_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=6, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_6_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=7, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_7_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=8, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_8_epochs')
    generate_graphs('mnist_results', 'fnr', independent='epochs', class_number=9, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fnr_30pc_9_epochs')



    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=0, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_0_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=1, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_1_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=2, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_2_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=3, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_3_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=4, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_4_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=5, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_5_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=6, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_6_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=7, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_7_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=8, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_8_epochs')
    generate_graphs('mnist_results', 'fpr', independent='epochs', class_number=9, subset_size=0.3,
                    save_file='mnist_graphs/mnist_fpr_30pc_9_epochs')



    # Generate various graphs for the FashionMNIST results:
    generate_graphs('fashion_results', 'test_loss', independent='epochs', subset_size=0.3,
                    save_file='fashion_graphs/fashion_test_loss_epochs')
    generate_graphs('fashion_results', 'accuracy', independent='epochs', subset_size=0.3,
                    save_file='fashion_graphs/fashion_accuracy_epochs')
    generate_graphs('fashion_results', 'epoch_duration', independent='epochs', subset_size=0.3,
                    save_file='fashion_graphs/fashion_epoch_duration_epochs')


    generate_graphs('fashion_results', 'test_loss', independent='subset_size', epoch_number=50,
                    save_file='fashion_graphs/fashion_test_loss_subsets')
    generate_graphs('fashion_results', 'accuracy', independent='subset_size', epoch_number=50,
                    save_file='fashion_graphs/fashion_accuracy_subsets')
    generate_graphs('fashion_results', 'epoch_duration', independent='subset_size', epoch_number=50,
                    save_file='fashion_graphs/fashion_epoch_duration_subsets')



    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=0, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_0_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=1, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_1_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=2, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_2_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=3, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_3_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=4, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_4_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=5, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_5_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=6, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_6_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=7, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_7_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=8, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_8_50_subsets')
    generate_graphs('fashion_results', 'fnr', independent='subset_size', class_number=9, epoch_number=50,
                    save_file='fashion_graphs/fashion_fnr_9_50_subsets')

    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=0, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_0_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=1, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_1_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=2, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_2_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=3, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_3_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=4, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_4_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=5, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_5_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=6, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_6_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=7, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_7_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=8, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_8_50_subsets')
    generate_graphs('fashion_results', 'fpr', independent='subset_size', class_number=9, epoch_number=50,
                    save_file='fashion_graphs/fashion_fpr_9_50_subsets')


    generate_graphs('fashion_results', 'fnr', independent='classes', epoch_number=15, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_15_classes')
    generate_graphs('fashion_results', 'fnr', independent='classes', epoch_number=50, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_50_classes')

    generate_graphs('fashion_results', 'fpr', independent='classes', epoch_number=15, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_15_classes')
    generate_graphs('fashion_results', 'fpr', independent='classes', epoch_number=50, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_50_classes')


    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=0, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_0_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=1, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_1_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=2, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_2_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=3, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_3_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=4, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_4_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=5, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_5_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=6, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_6_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=7, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_7_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=8, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_8_epochs')
    generate_graphs('fashion_results', 'fnr', independent='epochs', class_number=9, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fnr_30pc_9_epochs')



    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=0, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_0_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=1, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_1_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=2, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_2_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=3, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_3_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=4, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_4_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=5, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_5_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=6, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_6_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=7, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_7_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=8, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_8_epochs')
    generate_graphs('fashion_results', 'fpr', independent='epochs', class_number=9, subset_size=0.3,
                    save_file='fashion_graphs/fashion_fpr_30pc_9_epochs')

    

if __name__ == '__main__':
    main()