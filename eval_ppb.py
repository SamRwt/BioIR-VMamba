import os
import sys
import logging
from config import get_config
import torch
from defense import *
from attacker import *
from utils import *
import utils2
import gc

if __name__ == '__main__':
    #cleaning cache
    torch.cuda.empty_cache()
    gc.collect()
    #itrearation for dataset
    for dataset in ['image_net']:
        #itreation for defense strategy
        for purification_method in ['BioIr']:
            # accuracy = None
            #iteration for attack strategy
            for attack_type in ['class_pgd']:
                for classifier_name in ['vssm_tiny']:
                    accuracy = None
                    print(f'classifier used = {classifier_name}')
                    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                    #set config states
                    cfg = get_config(purification_method, dataset, attack_type, 0, 2, 1000)
                    cfg.NAME = f"{attack_type}"
                    cfg.OUTPUT_DIR = 'dir'
                    cfg.EXP = ''

                    #set base path for logging
                    base_path = f'results/{dataset}/{purification_method}/{attack_type}/{classifier_name}/'
                    if not os.path.exists(base_path):
                        os.makedirs(base_path)

                    #Madelogger object
                    logging.basicConfig(
                        level=logging.DEBUG,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[
                            logging.FileHandler(base_path + 'exp.log', 'w'),
                            logging.FileHandler(base_path + 'info.log', 'w'),
                            logging.StreamHandler(sys.stdout)
                        ]
                    )
                    logger = logging.getLogger()
                    # print(logger.handlers)

                    logger = logging.getLogger()
                    logger.setLevel(logging.DEBUG)

                    # Clear existing handlers
                    logger.handlers.clear()

                    # Create handlers
                    file_debug = logging.FileHandler(base_path + 'exp.log', 'w')
                    file_info = logging.FileHandler(base_path + 'info.log', 'w')
                    stream = logging.StreamHandler(sys.stdout)

                    file_debug.setLevel(logging.DEBUG)
                    file_info.setLevel(logging.INFO)
                    stream.setLevel(logging.INFO)

                    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

                    file_debug.setFormatter(formatter)
                    file_info.setFormatter(formatter)
                    stream.setFormatter(formatter)

                    logger.addHandler(file_debug)
                    logger.addHandler(file_info)
                    logger.addHandler(stream)

                    seeder = iter(range(int(1e9)))
                    logger.info('Configs:\n{:}\n{:}\n'.format(cfg, '-' * 30))

                    #defence config, stores atk,def,sigma,t_start
                    df_config = cfg.DEFENSE[cfg.DEFENSE.METHOD.upper()] #yaha pe df_config should contain complete config of purifier
                    #prepare defense model
                    diffusion = get_model(cfg.DEFENSE.DIFFUSION_NAME).cuda().eval()
                    #This is the noise scheduler for purification

                    classifier = get_model(classifier_name)

                    #prepare model = defense + classifier
                    model = get_defense(cfg.DEFENSE.METHOD)(diffusion, classifier,df_config)

                    train_loader, val_loader, train_dataset, val_dataset = utils2.get_imagenet_loaders(
                        data_dir="/storage/d23032/imagenet",
                        batch_size=cfg.DATA.BATCH_SIZE,
                        num_workers=4,
                        image_size=224,
                        labels_json="./labels.json",
                    )
                    test_loader = val_loader
                    print(f'Test loader length: {len(test_loader)}')
                    
                    #preprae attacker
                    attacker = get_attacker(cfg.ATTACK.METHOD)(model, cfg, logger, seeder)   #it's code in attacker.py
                    print("time to evaluate the model")
                    #evaluate the accuracy of model on clean images
                    if accuracy == None:
                        accuracy = attacker.evaluate_accuracy(test_loader)
                    print("time to evaluate the robustness")
                    #evaluate the accuracy of model on adversarial images
                    data, robustness = attacker.evaluate_robustness(test_loader)                    

                    for k, v in {**accuracy, **robustness}.items():
                        if 'loss' not in k:
                            logger.info('{:13}: {:8.3%}'.format(k, v))
