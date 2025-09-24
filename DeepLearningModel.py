# -*- coding: utf-8 -*-
"""
Created on Mon Apr  1 12:47:09 2024

@author: trardi.y
"""

import warnings
import pandas as pd 
import numpy as np
from platform import system
import pickle as pk
import time
import os

from tkinter.ttk import Combobox
from tkinter import *
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error
import time
from tensorflow.keras import layers
from keras.models import Sequential
from keras.layers import Dense, SimpleRNN
from keras import Sequential
from keras.layers import Conv1D, MaxPool1D,AveragePooling1D, Flatten, Dense, Dropout, BatchNormalization, LSTM, SimpleRNN
from sklearn import datasets,metrics
from sklearn.metrics import classification_report, mean_squared_error, r2_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
import tensorflow as tf
from tensorflow.keras.layers import Input, SimpleRNN, Dense, Dropout, Concatenate, Activation, Add
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow import keras
import threading
import multiprocessing
import concurrent.futures
from pytorch_tabnet.tab_model import TabNetClassifier
import torch 
from tabpfn import TabPFNClassifier
from vistabnet import VisTabNetClassifier
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from Memory import Memory
#from tab_transformer_pytorch import TabTransformerClassifier
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from lit_saint import Saint
from pytorch_tabular import TabularModel
from pytorch_tabular.config import DataConfig, OptimizerConfig, TrainerConfig, ExperimentConfig
from pytorch_tabular.models import TabNetModelConfig, CategoryEmbeddingModelConfig, AutoIntConfig, GatedAdditiveTreeEnsembleConfig
from pytorch_tabular.models import DANetConfig, MDNConfig, GANDALFConfig,  NodeConfig, FTTransformerConfig, TabTransformerConfig

from pytorch_tabular.tabular_model_tuner import TabularModelTuner
import torch

from lit_saint.config import SaintConfig, NetworkConfig, TransformerConfig, TrainConfig 
import traceback
import optuna
from tensorflow.keras.initializers import GlorotUniform, RandomUniform
import ydf
import keras_tuner as kt
import keras
from keras_tuner import HyperParameters
from pprint import pprint
import mlflow





#==================================================================================================================================================================
# Deep Learning Backend ========================================================================================================================================
#================================================================================================================================================================== 
class DeepLearningBackend:
    """" 
        DeepLearningBackend Class
        This class provides a backend for running various deep learning models, managing datasets, 
        and evaluating their performance. It includes methods for training, optimizing, and evaluating 
        different types of deep learning models such as MLP, CNN, RNN, LSTM, TabNet, TabTransformer, 
        Autoencoder, TabPFN, VisTabNet, Wide and Deep, and FTTransformer.
        Attributes:
        memory (Memory): An instance of the Memory class for managing datasets and configurations.
        root (str): The root directory for the backend.
        datasets_register (dict): A dictionary to register datasets.
        scores_metrics_dict (dict): A dictionary to store scores and metrics for models.
        allresults_dict (dict): A dictionary to store all results for models.
        abbreviation (dict): A dictionary mapping model abbreviations to their full names.
   """
    
     
    def __init__(self,memory,root):
        memory = Memory()
        self.memory = memory
        self.root=root
        self.datasets_register = memory.data
        self.model_configs = {
            
            "AutoInt": self._get_autoint_config,
            "GATE": self._get_gate_config,
            "DANet": self._get_danet_config,
            "CategoryEmbedding" : self._get_categoryembedding_config,
            "GANDALF": self._get_gandalf_config,
            "NODE": self._get_node_config,
            "FTTransformer": self._get_fttransformer_config,
            "TabNet": self._get_tabnet_config,
            "TabTransformer": self._get_tabtransformer_config,
             
        }

        

        
       
        # self.deep_learning_result_dict = self.memory.deep_learning_result_dict
        # self.progressbar = self.memory.progressbar
        # self.progressbar_comb = self.memory.progressbar_comb
        self.scores_metrics_dict = dict()
        self.allresults_dict = dict()
        self.abbreviation = {
                "lstm":"Long Short-Term Memory (LSTM)",
                "rnn":"Recurrent Neural Networks (RNN)",
                "cnn":"Convolutional Neural Network (CNN) ",
                "mlp":"MultiLayer Perceptron (MLP)",
                "tabnet":"TabNet Classifier",
                "tabtransformer":"TabTransformer",
                "autoencoder":"Autoencoder",
                "tabpfn":"Tabular Foundation Model",
                 
                "wide and deep":"Wide and Deep Model",
                "fttransformer":"FTTransformer",
                "node classifier":"Node Classifier",
                 
                "gate":"GATE Classifier",
                "autoint":"AutoInt",
                "danet":"DANet",
                "category embedding":"Category Embedding",
                "gandalf":"GANDALF",
                "resnet":"Residual Neural Network (ResNet)",
                 
                 
                

                }
    #==================================================================================================================================================================
    # Deep Learning Run ============================================================================================================================================
    #================================================================================================================================================================== 
    def replace_none(self, p):
        for key, value in p.items():
            if value == 'None':
                p[key] = None
        return p
    #==================================================================================================================================================================
    # Deep Learning Run ============================================================================================================================================
    #================================================================================================================================================================== 
    def run_dl(self):
        self.scores_metrics_dict, self.allresults_dict = self.dl_train()    
    #==================================================================================================================================================================
    # Returns =========================================================================================================================================================
    #================================================================================================================================================================== 
    def returnvalue(self):
        return self.scores_metrics_dict, self.allresults_dict
    #==================================================================================================================================================================
    # clf optimisation ================================================================================================================================================
    #==================================================================================================================================================================
    def clf_optimisation(self, clf_name, clf_params, profile_name="default", device_str="CPU:0", tracking_uri=None):

        scores_metrics = {}   
        allresults = pd.DataFrame()
          

        # Nom de run plus explicite et unique
        run_name = f"{clf_name}_{profile_name}_{int(time.time())}"
        
        # Démarrer le run MLflow
        if tracking_uri:
            mlflow.start_run(run_name=run_name)
            print(f"[{threading.current_thread().name}] MLflow run '{run_name}' démarré.")
        
        try:
            # Logger les paramètres de base immédiatement
            if tracking_uri:
                mlflow.log_param("model_name", clf_name)
                mlflow.log_param("profile_name", profile_name)
                mlflow.log_param("device", device_str)
                mlflow.log_param("thread_name", threading.current_thread().name)
                
                # Tags pour faciliter la recherche
                mlflow.set_tag("model_type", clf_name)
                mlflow.set_tag("profile", profile_name)
                mlflow.set_tag("status", "RUNNING")

             
            def flatten_dict(d, parent_key='', sep='.'):
                items = []
                for k, v in d.items():
                    new_key = parent_key + sep + str(k) if parent_key else str(k)
                    if isinstance(v, dict):
                        items.extend(flatten_dict(v, new_key, sep=sep).items())
                    elif isinstance(v, list) and len(v) == 1:
                        items.append((new_key, v[0]))
                    else:
                        items.append((new_key, str(v) if isinstance(v, (list, tuple)) else v))
                return dict(items)
 
            # Logger les hyperparamètres avec gestion d'erreur
            if tracking_uri:
                try:
                    flat_config = flatten_dict(clf_params)
                    # Limiter la longueur et nettoyer les paramètres
                    clean_config = {}
                    for key, value in flat_config.items():
                        if isinstance(value, str) and len(value) > 250:
                            clean_config[key] = value[:247] + "..."
                        elif value is not None:
                            clean_config[key] = value
                    
                    mlflow.log_params(clean_config)
                    print(f"[{threading.current_thread().name}] Paramètres loggés: {len(clean_config)} paramètres")
                except Exception as e:
                    print(f"[{threading.current_thread().name}] ATTENTION: Échec du logging des paramètres: {e}")
        
            # Récupération des données
            xapp = self.datasets_register["xdata_app"][:]
            yapp = self.datasets_register["ydata_app"][:]
            xval = self.datasets_register["xdata_val"]
            yval = self.datasets_register["ydata_val"]
            xtest = self.datasets_register["xdata_test"]
            ytest = self.datasets_register["ydata_test"]
        
            # Création du titre de simulation
            simulation = "CLF: " + self.abbreviation.get(clf_name.lower(), clf_name)
            
            # Dictionnaire de mapping des modèles
            model_methods = {
                'mlp': self.multilayerperceptron,
                'cnn': self.convolutionalneuralnetwork,
                'rnn': self.recurrentneuralnetworks,
                'lstm': self.longshorttermmemory,
                'tabnet': self.tabnet_model,
                'tabtransformer': self.tabtransformer_model,
                'autoencoder': self.autoencoder_classifier,
                'tabpfn': self.tabpfn_model,
                'wide and deep': self.wide_and_deep_model,
                'fttransformer': self.ft_transformer_model,
                'node classifier': self.node_model,
                'gate': self.gate_model,
                'autoint': self.autoint_model,
                "danet": self.danet_model,
                "category embedding": self.categoryembedding_model,
                "gandalf": self.gandalf_model,
                "resnet": self.resnet,
            }
            
            if clf_name.upper() != 'MLP':
                try:
                    xapp = xapp.reshape(xapp.shape[0], xapp.shape[1], 1)
                    if np.shape(xval)[0] > 0:
                        xval = xval.reshape(xval.shape[0], xval.shape[1], 1)
                    if np.shape(xtest)[0] > 0:
                        xtest = xtest.reshape(xtest.shape[0], xtest.shape[1], 1)
                except:
                    xapp = xapp.values.reshape(xapp.shape[0], xapp.shape[1], 1)
                    if np.shape(xval)[0] > 0:
                        xval = xval.values.reshape(xval.shape[0], xval.shape[1], 1)
                    if np.shape(xtest)[0] > 0:
                        xtest = xtest.values.reshape(xtest.shape[0], xtest.shape[1], 1)
            
            if clf_name.upper() == 'MLP':
                in_ind = xapp.shape[1]
                out_ind = len(np.unique(yapp))
            
            # Exécution du modèle
            clf_name_lower = clf_name.lower()
            
            if clf_name_lower in model_methods:
                print(f"[{threading.current_thread().name}] Démarrage de l'entraînement pour {clf_name}...")
                
                # Logger le début de l'entraînement
                if tracking_uri:
                    mlflow.log_metric("training_started", 1)
                    start_time = time.time()
                
                table = model_methods[clf_name_lower](simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params)
                
                # Logger la fin de l'entraînement
                if tracking_uri:
                    end_time = time.time()
                    mlflow.log_metric("training_completed", 1)
                    mlflow.log_metric("total_training_time", end_time - start_time)
            else:
                raise ValueError(f"Le modèle '{clf_name}' n'est pas pris en charge. Modèles disponibles: {', '.join(model_methods.keys())}")
            
            # Enregistrement des résultats
            scores_metrics[simulation] = table
            allresults = pd.DataFrame()
            for k in scores_metrics.keys():
                allresults = pd.concat([allresults, scores_metrics[k]], ignore_index=True)

            if tracking_uri and not allresults.empty:
                try:
                    results_row = allresults.iloc[0]
                    print(f"[{threading.current_thread().name}] Résultats obtenus: {allresults.shape[0]} lignes")
                    
                    metrics_to_log = {}
                    for col, val in results_row.items():
                        if isinstance(val, (int, float, np.number)) and not np.isnan(val):
                            metrics_to_log[col] = float(val)
                    
                    if metrics_to_log:
                        print(f"[{threading.current_thread().name}] Logging {len(metrics_to_log)} métriques:")
                        for metric, value in metrics_to_log.items():
                            print(f"  - {metric}: {value}")
                        
                        mlflow.log_metrics(metrics_to_log)
                        

                        
                        mlflow.set_tag("status", "SUCCESS")
                        mlflow.set_tag("metrics_count", len(metrics_to_log))
                    else:
                        print(f"[{threading.current_thread().name}] ATTENTION: Aucune métrique numérique trouvée")
                        mlflow.set_tag("status", "WARNING_NO_METRICS")
                        
                except Exception as e:
                    print(f"[{threading.current_thread().name}] ERREUR lors du logging des métriques: {e}")
                    mlflow.set_tag("status", "ERROR_LOGGING_METRICS")
                    mlflow.log_param("metrics_error", str(e))
            
            elif tracking_uri:
                print(f"[{threading.current_thread().name}] ATTENTION: Résultats vides pour {clf_name}")
                mlflow.set_tag("status", "WARNING_NO_RESULTS")
            
            return scores_metrics, allresults

        except Exception as e:
            error_msg = f"ERREUR lors de l'exécution de {clf_name} (Profil: {profile_name}): {str(e)}"
            print(f"[{threading.current_thread().name}] {error_msg}")
            traceback.print_exc()
            
            if tracking_uri:
                mlflow.set_tag("status", "FAILED")
                mlflow.log_param("error_message", str(e))
                mlflow.log_param("error_type", type(e).__name__)
                
                error_trace = traceback.format_exc()
                try:
                    mlflow.log_text(error_trace, "error_trace.txt")
                except:
                    pass
            
            return {}, pd.DataFrame([{"error": str(e), "model": clf_name, "profile": profile_name}])
        
        finally:
            # Toujours finir le run MLflow
            if tracking_uri:
                try:
                    mlflow.end_run()
                    print(f"[{threading.current_thread().name}] MLflow run terminé pour {clf_name}")
                except:
                    pass


    #==================================================================================================================================================================
    # dl advance settings =============================================================================================================================================
    #================================================================================================================================================================== 
    def dl_train(self):
        
        try:
            for clf_name in self.deep_learning_result_dict.keys():
                scores_metrics, allresults = self.clf_optimisation(clf_name,self.deep_learning_result_dict[clf_name])
                clf_name = clf_name.lower()
                k = "clf:" + clf_name 
                self.scores_metrics_dict[k] = scores_metrics
                self.allresults_dict[k] = allresults
                # self.progressbar[f"{clf_name}".lower()].set(1)
                # self.run_frame.update_idletasks()
        except Exception as e:
            print(f"Skipping invalid configuration due to fit error: {e}")
        # for item in self.progressbar.keys():    
        #      self.progressbar[item].stop()
        return self.scores_metrics_dict, self.allresults_dict
    
    def run_single_model_with_config(self, model_ui_name, specific_config_dict):

        print(f"Backend: Preparing to run single model '{model_ui_name}' via clf_optimisation.")
        print(f"Backend: Config for this run: {list(specific_config_dict.keys()) if isinstance(specific_config_dict, dict) else 'N/A'}")


        # Ensure data is loaded before calling clf_optimisation
        if not self.datasets_register or "xdata_app" not in self.datasets_register:
            print("Backend Error: Data not loaded. Cannot run single model.")
            return pd.DataFrame([{"model_name": model_ui_name, "error": "Data not loaded"}])

        try:
 
            _, df_model_metrics = self.clf_optimisation(
                clf_name=model_ui_name,   
                clf_params=specific_config_dict  
            )
            return df_model_metrics
        except Exception as e:
            print(f"Backend Error running single model {model_ui_name} via clf_optimisation: {e}")
            traceback.print_exc()
            return pd.DataFrame([{"model_name": model_ui_name, "error": str(e)}])

    def run_selected_model(self,selected_models, clf_params):

       # Définit le nombre de threads utilisés pour exécuter des opérations en parallèle entre elles
        tf.config.threading.set_inter_op_parallelism_threads(4)

       # Définit le nombre de threads utilisés pour exécuter des opérations en parallèle au sein d'une même opération
        tf.config.threading.set_intra_op_parallelism_threads(8)


        memory = Memory()
        num_cpus = multiprocessing.cpu_count()
        num_gpus = len(tf.config.list_physical_devices('GPU'))
        print(f"Number of CPUs: {num_cpus}, Number of GPUs: {num_gpus}")
        num_models = len(selected_models)
        max_workers = min(num_cpus, num_models)
        print(f"Using {max_workers} workers for {num_models} models")
            
        df_metrics = pd.DataFrame()
        futures = []

        model_params_pairs = []

        model_names = {
            "CNN": memory.cnn_params,
            "LSTM": memory.lstm_params,
            "RNN": memory.rnn_params,
            "MLP": memory.mlp_params,

            "TabNet": memory.tabnet_params,
            "Autoencoder": memory.autoencoder_params,
            "TabTransformer": memory.tabtransformer_params,
            "TabPFN": None,
           
            "Wide and Deep": memory.wideanddeep_params,
            "FTTransformer": memory.FTTransformer_params,
            "Node Classifier": memory.nodeclassifier_params,
            
            "GATE": memory.gate_params,
            "AutoInt": memory.autoint_params,
            "DANet": memory.danet_params,
            "Category Embedding": memory.categoryembedding_params,
            "GANDALF": memory.gandalf_params,

            "resnet": memory.resnet_params,
             
            
             
            

        }
        for model in selected_models:
            print(f"-- Processing {model} model --")

            clf_params = model_names.get(model, None)
                
            if clf_params is None and model not in model_names:
                print("there's no model selected")
                continue
                    
            print(f"Model parameters for {model}:")
            pprint(clf_params)
            model_params_pairs.append((model, clf_params))
            print(model_params_pairs)
            
        if num_gpus > 0:
            print("GPU detected — running on GPU(s)")
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_gpus) as executor:
                futures = [
                      executor.submit(self.clf_optimisation, model, params, f"GPU:{i % num_gpus}")
                      for i, (model, params) in enumerate(model_params_pairs)
                    ]
        else:
            print("No GPU detected — running on CPU")
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                      executor.submit(self.clf_optimisation, model, params)
                      for model, params in model_params_pairs
                    ]

        for future in concurrent.futures.as_completed(futures):
            try:
                  scores_metrics, allresults = future.result()
                  df_metrics = pd.concat([df_metrics, allresults], ignore_index=True)
            except Exception as e:
                  print(f"Model training failed with error: {e}")
                  print(traceback.format_exc())


        print('="========================="')
        print(df_metrics)
        print(f"Number of CPUs: {num_cpus}")
        print('="========================="')
        print(f"Scores and metrics for all models:")
        print('="========================="')
        print("number of models: ", num_models)
        print('="========================="')
        print(f"Max workers: {max_workers}")
            

        return df_metrics
    

    def run_experiment(self, tasks, tracking_uri=None):
        """
        Version améliorée avec meilleure gestion des runs MLflow
        """
        if tracking_uri:
            print(f"=== Configuration MLflow ===")
            print(f"Tracking URI: {tracking_uri}")
            
            try:
                mlflow.set_tracking_uri(tracking_uri)
                
                experiment_name = "Tabular Model Comparison"
                print(f"Expérience: {experiment_name}")
                
                try:
                    experiment = mlflow.get_experiment_by_name(experiment_name)
                    if experiment is None:
                        mlflow.create_experiment(experiment_name)
                        print(f"Expérience '{experiment_name}' créée")
                    else:
                        print(f"Expérience '{experiment_name}' trouvée")
                except:
                    mlflow.create_experiment(experiment_name)
                    print(f"Expérience '{experiment_name}' créée (fallback)")
                
                mlflow.set_experiment(experiment_name)
                print("=== Configuration MLflow terminée ===\n")
                
            except Exception as e:
                print(f"ERREUR: Configuration MLflow échouée: {e}")
                tracking_uri = None
        else:
            print("=== ATTENTION: Tracking MLflow désactivé ===\n")

        num_cpus = multiprocessing.cpu_count()
        num_gpus = len(tf.config.list_physical_devices('GPU'))
        num_tasks = len(tasks)
        
        if num_gpus > 0:
            max_workers = min(num_gpus, num_tasks)
            print(f"Mode GPU: {max_workers} workers pour {num_tasks} tâches")
        else:
            max_workers = min(num_cpus, num_tasks)
            print(f"Mode CPU: {max_workers} workers pour {num_tasks} tâches")

        df_metrics_final = pd.DataFrame()
        futures = []

    
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            
            for i, task in enumerate(tasks):
                model_name = task['model_ui_name']
                profile_name = task['profile_name']
                config_dict = task['config']

                # Conversion OmegaConf si nécessaire
                if hasattr(config_dict, 'to_container'):
                    from omegaconf import OmegaConf, SCMode
                    config_dict = OmegaConf.to_container(config_dict, resolve=True, structured_cfg_mode=SCMode.DICT_CONFIG)

                print(f"Soumission tâche {i+1}/{num_tasks}: Model='{model_name}', Profile='{profile_name}'")
                
                future = executor.submit(
                    self.clf_optimisation, 
                    model_name, 
                    clf_params=config_dict, 
                    profile_name=profile_name, 
                    tracking_uri=tracking_uri
                )
                futures.append((future, model_name, profile_name))

        print(f"\n=== Attente de la complétion des {len(tasks)} tâches ===\n")

        # Récupération des résultats
        for i, (future, model_name, profile_name) in enumerate(futures):
            try:
                print(f"Récupération résultats tâche {i+1}/{len(futures)}: {model_name}_{profile_name}")
                
                _, allresults = future.result()
                
                if allresults is not None and not allresults.empty:
                    # Vérifier si c'est une erreur
                    if 'error' in allresults.columns:
                        print(f"ERREUR: {model_name}_{profile_name} - {allresults.iloc[0]['error']}")
                    else:
                        # Ajouter les métadonnées
                        allresults['Profile'] = profile_name
                        allresults['Model'] = model_name
                        allresults['Task_ID'] = f"{model_name}_{profile_name}"
                        
                        print(f"SUCCÈS: {model_name}_{profile_name} - {allresults.shape[0]} résultats")
                    
                    df_metrics_final = pd.concat([df_metrics_final, allresults], ignore_index=True)
                else:
                    print(f"ATTENTION: {model_name}_{profile_name} - Aucun résultat")
                    
                    # Créer une ligne pour indiquer l'absence de résultats
                    empty_row = pd.DataFrame([{
                        'Model': model_name,
                        'Profile': profile_name,
                        'Task_ID': f"{model_name}_{profile_name}",
                        'status': 'no_results'
                    }])
                    df_metrics_final = pd.concat([df_metrics_final, empty_row], ignore_index=True)

            except Exception as e:
                print(f"ERREUR: {model_name}_{profile_name} - Exception: {str(e)}")
                
                error_row = pd.DataFrame([{
                    'Model': model_name,
                    'Profile': profile_name,
                    'Task_ID': f"{model_name}_{profile_name}",
                    'error': str(e),
                    'status': 'failed'
                }])
                df_metrics_final = pd.concat([df_metrics_final, error_row], ignore_index=True)

        print(f"\n{'='*60}")
        print(f"RÉSUMÉ DE L'EXPÉRIENCE")
        print(f"{'='*60}")
        print(f"Tâches traitées: {len(tasks)}")
        print(f"Résultats obtenus: {df_metrics_final.shape[0]} lignes")
        
        if not df_metrics_final.empty:
            print(f"Colonnes disponibles: {list(df_metrics_final.columns)}")
            
            # Statistiques par statut
            if 'status' in df_metrics_final.columns:
                status_counts = df_metrics_final['status'].value_counts()
                print(f"Statuts: {dict(status_counts)}")
            
            # Affichage des résultats
            print("\nRésultats détaillés:")
            print(df_metrics_final.to_string(max_rows=20))
        
        print(f"{'='*60}")
        
        return df_metrics_final
  
    
    #==================================================================================================================================================================
    #==================================================================================================================================================================
    #==================================================================================================================================================================
    def confusionmatrix(self, y_true, y_pred):    
        if len(np.unique(y_true)) <= 2:
            # create confusion matrix
            conf_mat = confusion_matrix(y_true, y_pred)
            # calculate overall accuracy
            accuracy = accuracy_score(y_true, y_pred)
            # calculate overall precision
            precision = precision_score(y_true, y_pred)
            # calculate overall recall (sensitivity)
            recall = recall_score(y_true, y_pred)
            # calculate overall f1-score
            fmeasure = f1_score(y_true, y_pred)
            # calculate specificity
            specificity = conf_mat[0, 0] / (conf_mat[0, 0] + conf_mat[0, 1])
        else:
            # create confusion matrix
            conf_mat = confusion_matrix(y_true, y_pred)
            # calculate overall accuracy
            accuracy = accuracy_score(y_true, y_pred)
            # calculate overall precision
            precision = precision_score(y_true, y_pred, average='macro')
            # calculate overall recall (sensitivity)
            recall = recall_score(y_true, y_pred, average='macro')
            # calculate overall f1-score (weighted average of precision and recall)
            fmeasure = f1_score(y_true, y_pred, average='macro')
            # calculate overall specificity
            specificity_ = []
            for i in range(conf_mat.shape[0]):
                true_negatives = sum(conf_mat[:, i]) - conf_mat[i, i]
                false_positives = sum(conf_mat[i, :]) - conf_mat[i, i]
                specificity_.append(true_negatives / (true_negatives + false_positives))
            specificity = sum(specificity_) / len(specificity_)
        return precision*100, recall*100, specificity*100, fmeasure*100, accuracy*100, conf_mat
    #==================================================================================================================================================================
    # optimizer =======================================================================================================================================================
    #==================================================================================================================================================================
    def optimizer_func(self,optimizer,lr):
        if optimizer == 'Adam':
            return tf.keras.optimizers.Adam(learning_rate=lr)
        if optimizer == 'SGD':
            return tf.keras.optimizers.SGD(learning_rate=lr)
        if optimizer == 'Rmsprop' or optimizer == 'RMSprop':
            return tf.keras.optimizers.RMSprop(learning_rate=lr)
        else:
            print("Optimizer not recognized. Defaulting to Adam.")
            # return tf.keras.optimizers.Adam(learning_rate=lr) # Default to Adam 
    #==================================================================================================================================================================
    # loss function ===================================================================================================================================================
    #==================================================================================================================================================================
    def loss_func(self,loss):
        if loss == 'Mean Squared Error (MSE)' or loss=='mean_squared_error':
            return 'mean_squared_error'
        if loss == 'Binary crossentropy' or loss =='binary_crossentropy':
            return 'binary_crossentropy'
        if loss == 'Categorical crossentropy' or loss=='categorical_crossentropy':
            return 'categorical_crossentropy'
        if loss == 'Sparse categorical crossentropy' or loss=='sparse_categorical_crossentropy':
            return 'sparse_categorical_crossentropy'
    #==================================================================================================================================================================
    # scores ==========================================================================================================================================================
    #==================================================================================================================================================================
    def scores_app_val_test(self, ypreda, yapp, ypredv, yval, ypredt, ytest, params):  
        # Initialize an empty DataFrame for classification report
        classificationreport = pd.DataFrame({'CLF Configuration': [],
                                            'precision-train':     [], 'recall-train':     [], 'specificity-train':     [], 'fscore-train':     [], 'accuracy-train':     [], 'misclassified-train':     [],
                                            'precision-validation':[], 'recall-validation':[], 'specificity-validation':[], 'fscore-validation':[], 'accuracy-validation':[], 'misclassified-validation':[],
                                            'precision-test':      [], 'recall-test':      [], 'specificity-test':      [], 'fscore-test':      [], 'accuracy-test':      [], 'misclassified-test':      []})
        
        # Get confusion matrix results for train, validation, and test sets
        app = self.confusionmatrix(yapp, ypreda)
        val = self.confusionmatrix(yval, ypredv)
        test = self.confusionmatrix(ytest, ypredt)

        # Calculate misclassified samples
        cmapp = int(app[5].sum() - sum(np.diag(app[5])))
        cmval = int(val[5].sum() - sum(np.diag(val[5])))
        cmtest = int(test[5].sum() - sum(np.diag(test[5])))

        # Create a new DataFrame with the current results
        new_row = pd.DataFrame({'CLF Configuration': [params],
                                'precision-train': [round(app[0],4)], 'recall-train': [round(app[1],4)], 'specificity-train': [round(app[2],4)], 'fscore-train': [round(app[3],4)], 'accuracy-train': [round(app[4],4)], 'misclassified-train': [cmapp],
                                'precision-validation':  [round(val[0],4)], 'recall-validation': [round(val[1],4)], 'specificity-validation': [round(val[2],4)], 'fscore-validation': [round(val[3],4)], 'accuracy-validation': [round(val[4],4)], 'misclassified-validation': [cmval],
                                 'precision-test': [round(test[0],4)], 'recall-test': [round(test[1],4)], 'specificity-test': [round(test[2],4)], 'fscore-test': [round(test[3],4)], 'accuracy-test': [round(test[4],4)], 'misclassified-test': [cmtest]})
        
        # Concatenate the new row with the classification report
        classificationreport = pd.concat([classificationreport, new_row], ignore_index=True)

        return classificationreport

    #==================================================================================================================================================================
    #==================================================================================================================================================================
    #==================================================================================================================================================================
    def scores_app_test(self, ypreda, yapp, ypredt, ytest, params):  
        # Initialize an empty DataFrame for the classification report
        classificationreport = pd.DataFrame({'CLF Configuration': [],
                                            'precision-train': [], 'recall-train': [], 'specificity-train': [], 'fscore-train': [], 'accuracy-train': [], 'misclassified-train': [],
                                            'precision-test':  [], 'recall-test':  [], 'specificity-test':  [], 'fscore-test':  [], 'accuracy-test':  [], 'misclassified-test':  []})
        
        # Get confusion matrix results for train and test sets
        app = self.confusionmatrix(yapp, ypreda)
        test = self.confusionmatrix(ytest, ypredt)

        # Calculate misclassified samples
        cmapp = int(app[5].sum() - sum(np.diag(app[5])))
        cmtest = int(test[5].sum() - sum(np.diag(test[5])))

        # Create a new DataFrame with the current results
        new_row = pd.DataFrame({'CLF Configuration': [params],
                                'precision-train': [round(app[0],4)], 'recall-train': [round(app[1],4)], 'specificity-train': [round(app[2],4)], 'fscore-train': [round(app[3],4)], 'accuracy-train': [round(app[4],4)], 'misclassified-train': [cmapp],
                                'precision-test': [round(test[0],4)], 'recall-test': [round(test[1],4)], 'specificity-test': [round(test[2],4)], 'fscore-test': [round(test[3],4)], 'accuracy-test': [round(test[4],4)], 'misclassified-test': [cmtest]})

        # Concatenate the new row with the classification report
        classificationreport = pd.concat([classificationreport, new_row], ignore_index=True)

        return classificationreport

    #==================================================================================================================================================================
    #==================================================================================================================================================================
    #==================================================================================================================================================================
    def scores_app(self, ypreda, yapp, params):  
        
        # Initialize an empty DataFrame for the classification report
        classificationreport = pd.DataFrame({'CLF Configuration': [], 
                                            'precision-train': [], 
                                            'recall-train': [], 
                                            'specificity-train': [], 
                                            'fscore-train': [], 
                                            'accuracy-train': [], 
                                            'misclassified-train': []})
        
        # Get confusion matrix results for the training set
        app = self.confusionmatrix(yapp, ypreda)

        # Calculate misclassified samples
        cmapp = int(app[5].sum() - sum(np.diag(app[5])))

        # Create a new DataFrame with the current results
        new_row = pd.DataFrame({'CLF Configuration': [params],
                                'precision-train': [round(app[0],4)], 
                                'recall-train': [round(app[1],4)], 
                                'specificity-train': [round(app[2],4)], 
                                'fscore-train': [round(app[3],4)], 
                                'accuracy-train': [round(app[4],4)], 
                                'misclassified-train': [cmapp]})

        # Concatenate the new row with the classification report
        classificationreport = pd.concat([classificationreport, new_row], ignore_index=True)

        return classificationreport
    
    def class_report_train_val_test(self,ypreda, yapp, ypredv, yval, ypredt, ytest, params):  
        """
        Generate a classification report for training, validation, and test sets.
    
           Parameters:
           - ypreda (array-like): Predicted labels for the training set.
           - yapp (array-like): True labels for the training set.
           - ypredv (array-like): Predicted labels for the validation set.
           - yval (array-like): True labels for the validation set.
           - ypredt (array-like): Predicted labels for the test set.
           - ytest (array-like): True labels for the test set.
           - params (str): Configuration parameters for the classifier.
        
           Returns:
           - pd.DataFrame: Classification report including precision, recall, specificity, F1-score,
                          accuracy, and misclassified samples for training, validation, and test sets.
        
           The method uses the confusion matrix metrics obtained from the confusionmatrix method to generate
           a comprehensive classification report. The report includes precision, recall, specificity,
           F1-score, accuracy, and misclassified samples for the training, validation, and test sets.
           The parameters used for the classifier configuration are also included in the report.

        """

        classificationreport = pd.DataFrame({'CLF Configuration': [],
                                            'precision-train':     [], 'recall-train':     [], 'specificity-train':     [], 'fscore-train':     [], 'accuracy-train':     [], 'misclassified-train':     [],
                                            'precision-validation':[], 'recall-validation':[], 'specificity-validation':[], 'fscore-validation':[], 'accuracy-validation':[], 'misclassified-validation':[],
                                            'precision-test':      [], 'recall-test':      [], 'specificity-test':      [], 'fscore-test':      [], 'accuracy-test':      [], 'misclassified-test':      []})
        
        app = self.confusionmatrix(yapp, ypreda)
        val = self.confusionmatrix(yval, ypredv)
        test = self.confusionmatrix(ytest, ypredt)
        cmapp = int(app[5].sum()-sum(np.diag(app[5])))
        cmval = int(val[5].sum()-sum(np.diag(val[5])))
        cmtest = int(test[5].sum()-sum(np.diag(test[5])))
        # Create a new DataFrame with the current results
        new_row = pd.DataFrame({'CLF Configuration': [params],
                                'precision-train': [round(app[0],4)], 'recall-train': [round(app[1],4)], 'specificity-train': [round(app[2],4)], 'fscore-train': [round(app[3],4)], 'accuracy-train': [round(app[4],4)], 'misclassified-train': [cmapp],
                                'precision-validation':  [round(val[0],4)], 'recall-validation': [round(val[1],4)], 'specificity-validation': [round(val[2],4)], 'fscore-validation': [round(val[3],4)], 'accuracy-validation': [round(val[4],4)], 'misclassified-validation': [cmval],
                                 'precision-test': [round(test[0],4)], 'recall-test': [round(test[1],4)], 'specificity-test': [round(test[2],4)], 'fscore-test': [round(test[3],4)], 'accuracy-test': [round(test[4],4)], 'misclassified-test': [cmtest]})
        
        # Concatenate the new row with the classification report
        classificationreport = pd.concat([classificationreport, new_row], ignore_index=True)
        return classificationreport 
    
    def class_report_train_test(self,ypreda, yapp, ypredt, ytest, params):  
        """
        Generate a classification report for training and test sets.

        Parameters:
        - ypreda (array-like): Predicted labels for the training set.
        - yapp (array-like): True labels for the training set.
        - ypredt (array-like): Predicted labels for the test set.
        - ytest (array-like): True labels for the test set.
        - params (str): Configuration parameters for the classifier.
    
        Returns:
        - pd.DataFrame: Classification report including precision, recall, specificity, F1-score,
                       accuracy, and misclassified samples for training and test sets.
    
        The method uses the confusion matrix metrics obtained from the confusionmatrix method to generate
        a comprehensive classification report. The report includes precision, recall, specificity,
        F1-score, accuracy, and misclassified samples for the training and test sets.
        The parameters used for the classifier configuration are also included in the report.
    
        """
        classificationreport = pd.DataFrame({'CLF Configuration': [],
                                            'precision-train': [], 'recall-train': [], 'specificity-train': [], 'fscore-train': [], 'accuracy-train': [], 'misclassified-train': [],
                                            'precision-test':  [], 'recall-test':  [], 'specificity-test':  [], 'fscore-test':  [], 'accuracy-test':  [], 'misclassified-test':  []})
        
        
        app = self.confusionmatrix(yapp, ypreda)
        test = self.confusionmatrix(ytest, ypredt)
        cmapp = int(app[5].sum()-sum(np.diag(app[5])))
        cmtest = int(test[5].sum()-sum(np.diag(test[5])))
        # Create a new DataFrame with the current results
        new_row = pd.DataFrame({'CLF Configuration': [params],
                                'precision-train': [round(app[0],4)], 'recall-train': [round(app[1],4)], 'specificity-train': [round(app[2],4)], 'fscore-train': [round(app[3],4)], 'accuracy-train': [round(app[4],4)], 'misclassified-train': [cmapp],
                                 'precision-test': [round(test[0],4)], 'recall-test': [round(test[1],4)], 'specificity-test': [round(test[2],4)], 'fscore-test': [round(test[3],4)], 'accuracy-test': [round(test[4],4)], 'misclassified-test': [cmtest]})
        
        # Concatenate the new row with the classification report
        classificationreport = pd.concat([classificationreport, new_row], ignore_index=True)
        return classificationreport 
    
    def class_report_train(self,ypreda, yapp, params):  
        """
        
        Generate a classification report for the training set.
        
            Parameters:
            - ypreda (array-like): Predicted labels for the training set.
            - yapp (array-like): True labels for the training set.
            - params (str): Configuration parameters for the classifier.
        
            Returns:
            - pd.DataFrame: Classification report including precision, recall, specificity, F1-score,
                           accuracy, and misclassified samples for the training set.
        
            The method uses the confusion matrix metrics obtained from the confusionmatrix method to generate
            a comprehensive classification report for the training set. The report includes precision, recall,
            specificity, F1-score, accuracy, and misclassified samples. The parameters used for the classifier
            configuration are also included in the report.

        """
        # Initialize an empty DataFrame for the classification report
        classificationreport = pd.DataFrame({'CLF Configuration': [], 
                                            'precision-train': [], 
                                            'recall-train': [], 
                                            'specificity-train': [], 
                                            'fscore-train': [], 
                                            'accuracy-train': [], 
                                            'misclassified-train': []})
        app = self.confusionmatrix(yapp, ypreda)
        cmapp = int(app[5].sum()-sum(np.diag(app[5])))
        # Create a new DataFrame with the current results
        new_row = pd.DataFrame({'CLF Configuration': [params],
                                'precision-train': [round(app[0],4)], 'recall-train': [round(app[1],4)], 'specificity-train': [round(app[2],4)], 'fscore-train': [round(app[3],4)], 'accuracy-train': [round(app[4],4)], 'misclassified-train': [cmapp]})
        
        # Concatenate the new row with the classification report
        classificationreport = pd.concat([classificationreport, new_row], ignore_index=True)
        
        return classificationreport 
    
    #==================================================================================================================================================================
    #==================================================================================================================================================================
    #==================================================================================================================================================================
    def convert_labels(self, y):
        if y.size == 0:
            return y
        if y.ndim > 1 and y.shape[1] > 1:
            return np.argmax(y, axis=1) 
        else:
            return y.flatten() if y.ndim > 1 else y  

 
    def multilayerperceptron(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params): 
        df_metrics = pd.DataFrame()
        local_dict= clf_params
        if any(key.startswith("model") for key in local_dict):
            pass
        else:
            local_dict = {"model": local_dict}

        from pprint import pprint
        print("this is the local_dict")
        pprint( local_dict)
        in_ind = xapp.shape[1]
        
        if len(yapp.shape) == 1:
            out_ind = 1   
            loss = 'binary_crossentropy'
            activation='sigmoid'

 
        else:
            out_ind = yapp.shape[1]   
            loss = 'categorical_crossentropy'
            activation='softmax'
            
        for n_item, item in enumerate(local_dict):
            model = Sequential()
            config = local_dict[item]
            print("this is for the mlp model")
            pprint(config)
            hp = config["hp_config"]
        
            hp = {key: value[0] if isinstance(value, list) and len(value) > 0 else value for key, value in hp.items()}
            lc =  config['layers_config']
            
            print("lc")
            pprint(lc)

            print("hp")
            pprint(hp)
            
            
            hl_index = [in_ind]+ [lc[i]["Number of Nodes"] for i in lc] + [out_ind]
            

            for i in range(len(lc)):
                if i==0:
                    model.add(Dense(hl_index[1], input_dim=hl_index[0], activation= activation, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080) ))
                    if float(hp['Drop ratio']) >0:
                        model.add(Dropout(float(hp['Drop ratio']), seed=8080))
                elif i==len(lc )-1:
                    model.add(Dense(out_ind, activation= activation, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                else:
                    model.add(Dense(hl_index[i+1], activation= activation, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                    if float(hp['Drop ratio']) > 0:
                        model.add(Dropout(float(hp['Drop ratio']), seed=8080))

            start_time = time.time()
            model.compile(optimizer= self.optimizer_func(hp["Optimizer"], hp["Learning rate"]),loss= loss ,metrics=['accuracy',keras.metrics.Precision(name='precision'),keras.metrics.Recall(name='recall')])    
            
            if hp["Activate Early Stopping"]:
                callback = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=3)
            

                print ("-" * 60)
                print("model.summary() : \n")
                model.summary()
                print ("-" * 60)

                model.fit(xapp ,yapp, epochs=hp["Number of epochs"], steps_per_epoch=10, callbacks=[callback])
            else:
                model.fit(xapp , yapp, epochs=hp["Number of epochs"], steps_per_epoch=10)
                
            train_time = time.time() - start_time
            pred_app = model.predict(xapp)
            
            
            if out_ind == 1:
                # Classification binaire: seuil à 0.5
                ypreda = (pred_app >= 0.5).astype(int).flatten()
            else:
                # Classification multiclasse: argmax
                ypreda = np.argmax(pred_app, axis=1)
            
            if np.shape(xval)[0]>0:
                pred_val = model.predict(xval)
                if out_ind == 1:
                    ypredv = (pred_val >= 0.5).astype(int).flatten()
                else:
                    ypredv = np.argmax(pred_val, axis=1)
                
            if np.shape(xtest)[0]>0: 
                pred_test = model.predict(xtest)
                if out_ind == 1:
                    ypredt = (pred_test >= 0.5).astype(int).flatten()
                else:
                    ypredt = np.argmax(pred_test, axis=1)
            
            
            def convert_labels(y):
                if y.size == 0:
                    return y
                if y.ndim > 1 and y.shape[1] > 1:
                    # One-hot vers entiers
                    return np.argmax(y, axis=1)
                else:
                    
                    return y.flatten() if y.ndim > 1 else y

            
            
            yapp_final = convert_labels(yapp)
            yval_final = convert_labels(yval)
            ytest_final = convert_labels(ytest)
            
             
            if np.shape(xval)[0]>0 and np.shape(xtest)[0]>0:
                sc = self.class_report_train_val_test(ypreda, yapp_final, ypredv, yval_final, ypredt, ytest_final, item)
                
            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]>0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredt, ytest_final, item)

            elif np.shape(xval)[0]>0 and np.shape(xtest)[0]==0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredv, yval_final, item)

            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]==0:             
                sc = self.class_report_train(ypreda, yapp_final, item)

            
            
            sc["time-train"] = round(train_time, 8)
            df_metrics = pd.concat([df_metrics, sc], ignore_index=True)

        df_metrics.insert(0, 'Model ID', list(np.repeat(simulation, np.shape(df_metrics)[0], axis=0)))  
        return df_metrics
    
    def convolutionalneuralnetwork(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params): 
        df_metrics = pd.DataFrame()
        local_dict= clf_params
        if any(key.startswith("model") for key in local_dict):
            pass
        else:
            local_dict = {"model": local_dict}

        num_classes = len(yapp.shape)
        if num_classes == 2:
            task_type = "binary"
            out_ind = 1
            final_activation = "sigmoid"
            loss_name = "binary_crossentropy"
        else:
            task_type = "multiclass"
            out_ind = num_classes
            final_activation = "softmax"
            loss_name = "categorical_crossentropy"
            
        for n_item, item in enumerate(local_dict):
            model = Sequential()
            cnn_info = local_dict[item]["CNN"]
            mlp_info = local_dict[item]["MLP"]
            hp = mlp_info["hp_config"]
            layer_types = [ list(i.keys())[0] for i in list(cnn_info.values())]
            
            for i in range(len(cnn_info)):
                if i == 0:
                    model.add(Conv1D(filters=cnn_info[i]['Convolutional layer']['Number of Filters/Kernels'][0],
                                     kernel_size=cnn_info[i]['Convolutional layer']['Filters/Kernels size'][0], 
                                     activation=cnn_info[i]['Convolutional layer']['Activation function'][0].lower(), 
                                     input_shape=(np.shape(xapp)[1],1), padding = cnn_info[i]['Convolutional layer']['Padding'][0], 
                                     strides = cnn_info[i]['Convolutional layer']['Strides'][0], 
                                     kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                    model.add(BatchNormalization())
                elif layer_types[i] == "Convolutional layer":
                    model.add(Conv1D(filters=cnn_info[i]['Convolutional layer']['Number of Filters/Kernels'][0],
                                     kernel_size=cnn_info[i]['Convolutional layer']['Filters/Kernels size'][0], 
                                     activation=cnn_info[i]['Convolutional layer']['Activation function'][0].lower(),
                                     padding = cnn_info[i]['Convolutional layer']['Padding'][0], 
                                     strides = cnn_info[i]['Convolutional layer']['Strides'][0], 
                                     kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                    model.add(BatchNormalization())
                elif layer_types[i] == "Pooling layer":
                    if cnn_info[i]["Pooling layer"]['Type of Pooling Layer'] == 'Max Pooling':
                        model.add(MaxPool1D(pool_size=2, strides=1, padding='same'))
                    elif cnn_info[i]["Pooling layer"]['Type of Pooling Layer']  == 'Average Pooling':
                        model.add(AveragePooling1D(pool_size=2, strides=1, padding='same'))
                elif  layer_types[i] == "Drop out layer":
                    model.add(Dropout(cnn_info[i]["Drop out layer"]["Drop Ratio"][0], seed=8080 ))
            model.add(Flatten())
            
            try:
                for i in range(len(mlp_info)):
                    model.add(Dense(mlp_info["layers_config"][i+1]["Number of Nodes"][0], activation=mlp_info["layers_config"][i+1]["Activation Function"][0].lower(),
                                     kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                model.add(Dense(out_ind, activation= final_activation, 
                                kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
            except:
                for i in range(len(mlp_info)):
                    model.add(Dense(mlp_info["layers_config"][i+1]["Number of Nodes"], activation=mlp_info["layers_config"][i+1]["Activation Function"][0].lower(),
                                     kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                model.add(Dense(out_ind, activation=mlp_info["layers_config"][len(mlp_info)]["Activation Function"][0].lower(), 
                                kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                

            
            start_time = time.time()
            model.compile(optimizer= self.optimizer_func(hp["Optimizer"][0], hp["Learning rate"][0]),loss= loss_name,
                          metrics=['accuracy',tf.keras.metrics.Precision(name='precision'),tf.keras.metrics.Recall(name='recall')])
            print(model.fit(x=xapp,y=yapp,epochs=2, steps_per_epoch=10))
            if  hp["Activate Early Stopping"]:
                callback = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=3)
                print(hp["Number of epochs"][0])
                model.fit(xapp ,yapp, epochs=hp["Number of epochs"][0], steps_per_epoch=10, callbacks=[callback])
            else:
                model.fit(xapp , yapp, epochs=hp["Number of epochs"][0], steps_per_epoch=10)
                        
            print ("-" * 60)
            print("model.summary() : \n")
            model.summary()
            print ("-" * 60)
            
            train_time = time.time() - start_time
            pred_app = model.predict(xapp)
            
             
            if out_ind == 1:
                 
                ypreda = (pred_app >= 0.5).astype(int).flatten()
            else:
            
                ypreda = np.argmax(pred_app, axis=1)
            
            if np.shape(xval)[0]>0:
                pred_val = model.predict(xval)
                if out_ind == 1:
                    ypredv = (pred_val >= 0.5).astype(int).flatten()
                else:
                    ypredv = np.argmax(pred_val, axis=1)
                
            if np.shape(xtest)[0]>0: 
                pred_test = model.predict(xtest)
                if out_ind == 1:
                    ypredt = (pred_test >= 0.5).astype(int).flatten()
                else:
                    ypredt = np.argmax(pred_test, axis=1)
            
            
            def convert_labels(y):
                if y.size == 0:
                    return y
                if y.ndim > 1 and y.shape[1] > 1:
                    # One-hot vers entiers
                    return np.argmax(y, axis=1)
                else:
                    # Déjà au bon format (entiers ou binaire)
                    return y.flatten() if y.ndim > 1 else y
    
            
             
            yapp_final = convert_labels(yapp)
            yval_final = convert_labels(yval)
            ytest_final = convert_labels(ytest)
            
            
            if np.shape(xval)[0]>0 and np.shape(xtest)[0]>0:
                sc = self.class_report_train_val_test(ypreda, yapp_final, ypredv, yval_final, ypredt, ytest_final, item)
                
            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]>0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredt, ytest_final, item)
    
            elif np.shape(xval)[0]>0 and np.shape(xtest)[0]==0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredv, yval_final, item)
    
            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]==0:             
                sc = self.class_report_train(ypreda, yapp_final, item)
    
            
            
            sc["time-train"] = round(train_time, 8)
            df_metrics = pd.concat([df_metrics, sc], ignore_index=True)
    
        df_metrics.insert(0, 'Model ID', list(np.repeat(simulation, np.shape(df_metrics)[0], axis=0)))  
        return df_metrics

    def recurrentneuralnetworks(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params): 
        df_metrics = pd.DataFrame()
        local_dict= clf_params
        if any(key.startswith("model") for key in local_dict):
            pass 
        else:
            local_dict = {"model": local_dict}

        num_classes = len(yapp.shape)
        if num_classes == 2:
            task_type = "binary"
            out_ind = 1
            final_activation = "sigmoid"
            loss_name = "binary_crossentropy"
        else:
            task_type = "multiclass"
            out_ind = num_classes
            final_activation = "softmax"
            loss_name = "categorical_crossentropy"

        for n_item, item in enumerate(local_dict):
            model = Sequential()
            rnn_info = local_dict[item]["RNN"]
            mlp_info = local_dict[item]["MLP"]
            hp = mlp_info["hp_config"]
            
            layer_types = [ list(i.keys())[0] for i in list(rnn_info.values())]
            last_r_nn_index = layer_types[::-1].index('Simple RNN layer') 
            
            print("first last rnn index")
            print(last_r_nn_index)
            last_r_nn_index = len(layer_types) - 1 - last_r_nn_index 
            
            print("last last rnn index")
            print(last_r_nn_index)

            print("layer types ", len(layer_types))

            xapp = xapp.reshape(xapp.shape[0], 1, xapp.shape[1])
            if xval.size > 0:
                xval = xval.reshape(xval.shape[0], 1, xval.shape[1])
            if xtest.size > 0:
                xtest = xtest.reshape(xtest.shape[0], 1, xtest.shape[1])
            
            for i in range(len(rnn_info)):
                if i == 0 and i != last_r_nn_index:
                    model.add(SimpleRNN(int(rnn_info[i]["Simple RNN layer"]["Units of Next"][0]),
                                        return_sequences=True, 
                                        activation=rnn_info[i]["Simple RNN layer"]["Activation Function"][0].lower(), 
                                        input_shape=xapp.shape[1:],
                                        kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080), 
                                        recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=8080)))
                    
                if i == 0 and i == last_r_nn_index:
                    model.add(SimpleRNN(int(rnn_info[i]["Simple RNN layer"]["Units of Next"][0]), 
                                        activation=rnn_info[i]["Simple RNN layer"]["Activation Function"][0].lower(), 
                                        input_shape=xapp.shape[1:],
                                        kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080), 
                                        recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=8080)))
                    
                elif layer_types[i] == "Simple RNN layer" and i != last_r_nn_index:
                    model.add(SimpleRNN(int(rnn_info[i]["Simple RNN layer"]["Units of Next"][0]),
                                        return_sequences=True, 
                                        activation=rnn_info[i]["Simple RNN layer"]["Activation Function"][0].lower(), 
                                        kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080), 
                                        recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=8080)))
                    
                elif layer_types[i] == "Simple RNN layer" and i == last_r_nn_index:
                    model.add(SimpleRNN(int(rnn_info[i]["Simple RNN layer"]["Units of Next"][0]), 
                                        activation=rnn_info[i]["Simple RNN layer"]["Activation Function"][0].lower(), 
                                        kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080), 
                                        recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=8080)))
                    
                elif layer_types[i] == "Drop out layer":
                    model.add(Dropout(rnn_info[i]["Drop out layer"]["Drop Ratio"][0] , seed=8080))
            try:
                for i in range(len(mlp_info)):
                    model.add(Dense(mlp_info["layers_config"][i+1]["Number of Nodes"][0], 
                                    activation=mlp_info["layers_config"][i+1]["Activation Function"][0].lower(), 
                                    kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
            except:
                for i in range(len(mlp_info)):
                    model.add(Dense(mlp_info["layers_config"][i+1]["Number of Nodes"], 
                                    activation=mlp_info["layers_config"][i+1]["Activation Function"][0].lower(), 
                                    kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
            
            model.add(Dense(out_ind, activation= final_activation, 
                            kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
            
            
            start_time = time.time()
            model.compile(optimizer= self.optimizer_func(hp["Optimizer"][0], hp["Learning rate"][0]),loss=loss_name ,metrics=['accuracy',keras.metrics.Precision(name='precision'),keras.metrics.Recall(name='recall')])
            if hp["Activate Early Stopping"]:
                callback = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=3)
                
                model.fit(xapp ,yapp, epochs=hp["Number of epochs"][0], steps_per_epoch=10, callbacks=[callback])
            else:
                model.fit(xapp , yapp, epochs=hp["Number of epochs"][0], steps_per_epoch=10)

            print ("-" * 60)
            print("model.summary() : \n")
            model.summary()
            print ("-" * 60)
            
            train_time = time.time() - start_time
            pred_app = model.predict(xapp)
            
            # ADAPTATION DES PRÉDICTIONS SELON LE TYPE DE SORTIE
            if out_ind == 1:
                # Classification binaire: seuil à 0.5
                ypreda = (pred_app >= 0.5).astype(int).flatten()
            else:
                # Classification multiclasse: argmax
                ypreda = np.argmax(pred_app, axis=1)
            
            if np.shape(xval)[0]>0:
                pred_val = model.predict(xval)
                if out_ind == 1:
                    ypredv = (pred_val >= 0.5).astype(int).flatten()
                else:
                    ypredv = np.argmax(pred_val, axis=1)
                
            if np.shape(xtest)[0]>0: 
                pred_test = model.predict(xtest)
                if out_ind == 1:
                    ypredt = (pred_test >= 0.5).astype(int).flatten()
                else:
                    ypredt = np.argmax(pred_test, axis=1)
            
            # FONCTION POUR CONVERTIR LES ÉTIQUETTES DE FAÇON COHÉRENTE
            def convert_labels(y):
                if y.size == 0:
                    return y
                if y.ndim > 1 and y.shape[1] > 1:
                    # One-hot vers entiers
                    return np.argmax(y, axis=1)
                else:
                    # Déjà au bon format (entiers ou binaire)
                    return y.flatten() if y.ndim > 1 else y
    
            
            # CONVERSION DES ÉTIQUETTES VRAIES
            yapp_final = convert_labels(yapp)
            yval_final = convert_labels(yval)
            ytest_final = convert_labels(ytest)
            
            # APPELS DE FONCTION AVEC LES DONNÉES CONVERTIES
            if np.shape(xval)[0]>0 and np.shape(xtest)[0]>0:
                sc = self.class_report_train_val_test(ypreda, yapp_final, ypredv, yval_final, ypredt, ytest_final, item)
                
            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]>0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredt, ytest_final, item)
    
            elif np.shape(xval)[0]>0 and np.shape(xtest)[0]==0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredv, yval_final, item)
    
            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]==0:             
                sc = self.class_report_train(ypreda, yapp_final, item)
    
            
            
            sc["time-train"] = round(train_time, 8)
            df_metrics = pd.concat([df_metrics, sc], ignore_index=True)
    
        df_metrics.insert(0, 'Model ID', list(np.repeat(simulation, np.shape(df_metrics)[0], axis=0)))  
        return df_metrics

    def longshorttermmemory(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params): 
        df_metrics = pd.DataFrame()
        local_dict= clf_params
        if any(key.startswith("model") for key in local_dict):
            pass
        else:
            local_dict = {"model": local_dict}

        num_classes = len(yapp.shape)
        if num_classes == 2:
            task_type = "binary"
            out_ind = 1
            final_activation = "sigmoid"
            loss_name = "binary_crossentropy"
        else:
            task_type = "multiclass"
            out_ind = num_classes
            final_activation = "softmax"
            loss_name = "categorical_crossentropy"

            xapp = xapp.reshape(xapp.shape[0], 1, xapp.shape[1])
            if xval.size > 0:
                xval = xval.reshape(xval.shape[0], 1, xval.shape[1])
            if xtest.size > 0:
                xtest = xtest.reshape(xtest.shape[0], 1, xtest.shape[1])
            
        for n_item, item in enumerate(local_dict):
            model = Sequential()
            lstm_info = local_dict[item]["LSTM"]
            mlp_info = local_dict[item]["MLP"]
            hp = mlp_info["hp_config"]
            layer_types = [ list(i.keys())[0] for i in list(lstm_info.values())]
            last_lstm_index = layer_types[::-1].index('Simple LSTM layer') 
            last_lstm_index = len(layer_types) - 1 - last_lstm_index 
            for i in range(len(lstm_info)):
                if i == 0 and i != last_lstm_index:
                    model.add(LSTM(int(lstm_info[i]["Simple LSTM layer"]["Units of Next"][0]), 
                                   input_shape=(xapp.shape[1:]), 
                                   return_sequences=True, 
                                   activation=lstm_info[i]["Simple LSTM layer"]["Activation Function"][0].lower(), 
                                   kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080), 
                                   recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=8080)))
                    
                elif i == 0 and i == last_lstm_index:
                    model.add(LSTM(int(lstm_info[i]["Simple LSTM layer"]["Units of Next"][0]), input_shape=(xapp.shape[1:]),  activation=lstm_info[i]["Simple LSTM layer"]["Activation Function"][0].lower(), kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080), recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=8080)))
                elif layer_types[i] == "Simple LSTM layer" and i != last_lstm_index:
                    model.add(LSTM(int(lstm_info[i]["Simple LSTM layer"]["Units of Next"][0]),  activation=lstm_info[i]["Simple LSTM layer"]["Activation Function"][0].lower(),return_sequences = True, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080), recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=8080)))
                elif layer_types[i] == "Simple LSTM layer" and i == last_lstm_index:
                    model.add(LSTM(int(lstm_info[i]["Simple LSTM layer"]["Units of Next"][0]),  activation=lstm_info[i]["Simple LSTM layer"]["Activation Function"][0].lower(), kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080), recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=8080)))
                elif layer_types[i] == "Drop out layer":
                    model.add(Dropout(lstm_info[i]["Drop out layer"]["Drop Ratio"][0] , seed=8080))
            try:
                for i in range(len(mlp_info)):
                    model.add(Dense(mlp_info["layers_config"][i+1]["Number of Nodes"][0], activation=mlp_info["layers_config"][i+1]["Activation Function"][0].lower(), kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                model.add(Dense(out_ind, activation=final_activation, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
            except:
                for i in range(len(mlp_info)):
                    model.add(Dense(mlp_info["layers_config"][i+1]["Number of Nodes"], activation=mlp_info["layers_config"][i+1]["Activation Function"][0].lower(), kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
                model.add(Dense(out_ind, activation=final_activation, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080)))
            

            start_time = time.time()
            model.compile(optimizer= self.optimizer_func(hp["Optimizer"], hp["Learning rate"]),loss=loss_name, metrics=['accuracy',keras.metrics.Precision(name='precision'),keras.metrics.Recall(name='recall')])
            if hp["Activate Early Stopping"]:
                callback = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=3)
                model.fit(xapp ,yapp, epochs=hp["Number of epochs"], steps_per_epoch=10, callbacks=[callback])
            else:
                model.fit(xapp , yapp, epochs=hp["Number of epochs"], steps_per_epoch=10)
            
            print ("-" * 60)
            print("model.summary() : \n")
            model.summary()
            print ("-" * 60)
            
            train_time = time.time() - start_time
            pred_app = model.predict(xapp)
            
             
            if out_ind == 1:
                # Classification binaire: seuil à 0.5
                ypreda = (pred_app >= 0.5).astype(int).flatten()
            else:
                # Classification multiclasse: argmax
                ypreda = np.argmax(pred_app, axis=1)
            
            if np.shape(xval)[0]>0:
                pred_val = model.predict(xval)
                if out_ind == 1:
                    ypredv = (pred_val >= 0.5).astype(int).flatten()
                else:
                    ypredv = np.argmax(pred_val, axis=1)
                
            if np.shape(xtest)[0]>0: 
                pred_test = model.predict(xtest)
                if out_ind == 1:
                    ypredt = (pred_test >= 0.5).astype(int).flatten()
                else:
                    ypredt = np.argmax(pred_test, axis=1)
            
             
            def convert_labels(y):
                if y.size == 0:
                    return y
                if y.ndim > 1 and y.shape[1] > 1:
                    # One-hot vers entiers
                    return np.argmax(y, axis=1)
                else:
                    # Déjà au bon format (entiers ou binaire)
                    return y.flatten() if y.ndim > 1 else y
    
            
            # CONVERSION DES ÉTIQUETTES VRAIES
            yapp_final = convert_labels(yapp)
            yval_final = convert_labels(yval)
            ytest_final = convert_labels(ytest)
            
            # APPELS DE FONCTION AVEC LES DONNÉES CONVERTIES
            if np.shape(xval)[0]>0 and np.shape(xtest)[0]>0:
                sc = self.class_report_train_val_test(ypreda, yapp_final, ypredv, yval_final, ypredt, ytest_final, item)
                
            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]>0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredt, ytest_final, item)
    
            elif np.shape(xval)[0]>0 and np.shape(xtest)[0]==0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredv, yval_final, item)
    
            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]==0:             
                sc = self.class_report_train(ypreda, yapp_final, item)
    
            
            
            sc["time-train"] = round(train_time, 8)
            df_metrics = pd.concat([df_metrics, sc], ignore_index=True)
    
        df_metrics.insert(0, 'Model ID', list(np.repeat(simulation, np.shape(df_metrics)[0], axis=0)))  
        return df_metrics

    def vistabnetclassifier(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params):
        df_metrics = pd.DataFrame()
        local_dict = clf_params
        if any(key.startswith("model") for key in local_dict):
            pass
        else:
            local_dict = {"model": local_dict}

        from pprint import pprint
        print("this is the local_dict")
        pprint( local_dict)
        in_ind = xapp.shape[1]
        
        if len(yapp.shape) == 1:
            out_ind = 1  # For 1D binary classification
            loss = 'binary_crossentropy'
            activation='sigmoid'

 
        else:
            out_ind = yapp.shape[1]  # For 2D multi-class
            loss = 'categorical_crossentropy'
            activation='softmax'
            
        for n_item, item in enumerate(local_dict):
            model = Sequential()
            config = local_dict[item]
            print("this is for the mlp model")
            pprint(config)
            hp = config["hp_config"]
            
        model = VisTabNetClassifier(
            input_features= xapp.shape[1],
            classes= len(np.unique(yapp))
        )
        start_time = time.time()
        
        model.fit(xapp, yapp, eval_X=xval, eval_y=yval, lr=hp["Learning rate"], epochs=100, batch_size=32, verbose=True)
            
        print ("-" * 60)
        print("model.summary() : \n")
        model.summary()
        print ("-" * 60)
            
        train_time = time.time() - start_time
        pred_app = model.predict(xapp)
            
             
        if out_ind == 1:
            # Classification binaire: seuil à 0.5
            ypreda = (pred_app >= 0.5).astype(int).flatten()
        else:
            # Classification multiclasse: argmax
            ypreda = np.argmax(pred_app, axis=1)
        
        if np.shape(xval)[0]>0:
            pred_val = model.predict(xval)
            if out_ind == 1:
                ypredv = (pred_val >= 0.5).astype(int).flatten()
            else:
                ypredv = np.argmax(pred_val, axis=1)
            
        if np.shape(xtest)[0]>0: 
            pred_test = model.predict(xtest)
            if out_ind == 1:
                ypredt = (pred_test >= 0.5).astype(int).flatten()
            else:
                ypredt = np.argmax(pred_test, axis=1)
            
             
        def convert_labels(y):
            if y.size == 0:
                return y
            if y.ndim > 1 and y.shape[1] > 1:
                # One-hot vers entiers
                return np.argmax(y, axis=1)
            else:
                # Déjà au bon format (entiers ou binaire)
                return y.flatten() if y.ndim > 1 else y

        
        # CONVERSION DES ÉTIQUETTES VRAIES
        yapp_final = convert_labels(yapp)
        yval_final = convert_labels(yval)
        ytest_final = convert_labels(ytest)
        
        # APPELS DE FONCTION AVEC LES DONNÉES CONVERTIES
        if np.shape(xval)[0]>0 and np.shape(xtest)[0]>0:
            sc = self.class_report_train_val_test(ypreda, yapp_final, ypredv, yval_final, ypredt, ytest_final, item)
            
        elif np.shape(xval)[0]==0 and np.shape(xtest)[0]>0: 
            sc = self.class_report_train_test(ypreda, yapp_final, ypredt, ytest_final, item)

        elif np.shape(xval)[0]>0 and np.shape(xtest)[0]==0: 
            sc = self.class_report_train_test(ypreda, yapp_final, ypredv, yval_final, item)

        elif np.shape(xval)[0]==0 and np.shape(xtest)[0]==0:             
            sc = self.class_report_train(ypreda, yapp_final, item)
    
            
            
            sc["time-train"] = round(train_time, 8)
            df_metrics = pd.concat([df_metrics, sc], ignore_index=True)
    
        df_metrics.insert(0, 'Model ID', list(np.repeat(simulation, np.shape(df_metrics)[0], axis=0)))  
        return df_metrics
    
    def resnet(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params):
        df_metrics = pd.DataFrame()
        local_dict = clf_params
        if not any(key.startswith("model") for key in local_dict):
            local_dict = {"model": local_dict}

        from pprint import pprint
        print("this is the local_dict")
        pprint(local_dict)

        in_ind = xapp.shape[1]

        if len(yapp.shape) == 1 or yapp.shape[1] == 1:
            out_ind = 1
            loss = 'binary_crossentropy'
            output_activation = 'sigmoid'
        else:
            out_ind = yapp.shape[1]
            loss = 'categorical_crossentropy'
            output_activation = 'softmax'

        def residual_block(x, neurons, activation, drop_ratio, seed):
            """Crée un bloc résiduel pour les données tabulaires."""
            fx = Dense(neurons, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=seed))(x)
            fx = BatchNormalization()(fx)
            fx = Activation(activation)(fx)
            
            if float(drop_ratio) > 0:
                fx = Dropout(float(drop_ratio), seed=seed)(fx)

            fx = Dense(neurons, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=seed))(fx)
            fx = BatchNormalization()(fx)

            # Connexion résiduelle (skip connection)
            # Si les dimensions ne correspondent pas, projetez l'entrée `x` pour qu'elle corresponde.
            if x.shape[-1] != neurons:
                x = Dense(neurons, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=seed))(x)

            # Ajout de la connexion résiduelle
            add = Add()([x, fx])
            output = Activation(activation)(add)
            return output

        for n_item, item in enumerate(local_dict):
            config = local_dict[item]
            print(f"--- Configuration pour le modèle ResNet: {item} ---")
            pprint(config)
            
            hp = config["hp_config"]
            hp = {key: value[0] if isinstance(value, list) and len(value) > 0 else value for key, value in hp.items()}
            
            lc = config['layers_config']
            
            # Définition du modèle avec l'API Fonctionnelle
            inputs = Input(shape=(in_ind,))
            x = inputs # Le tenseur x sera passé à travers les couches

            # Première couche pour amener les données à la bonne dimensionnalité si nécessaire
            if lc:
                # Correct
                first_layer_nodes = lc[0]["Number of Nodes"]
                x = Dense(first_layer_nodes, activation='relu', kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080))(x)
                x = BatchNormalization()(x)

            # Construction des blocs résiduels
            for layer_conf in lc:
                nodes = layer_conf["Number of Nodes"]
                x = residual_block(x, nodes, activation='relu', drop_ratio=hp['Drop ratio'], seed=8080)

            # Couche de sortie
            outputs = Dense(out_ind, activation=output_activation, kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=8080))(x)

            model = Model(inputs=inputs, outputs=outputs)
            
            start_time = time.time()
            model.compile(optimizer=self.optimizer_func(hp["Optimizer"], hp["Learning rate"]), loss=loss, metrics=['accuracy', keras.metrics.Precision(name='precision'), keras.metrics.Recall(name='recall')])

            print("-" * 60)
            print("model.summary() : \n")
            model.summary()
            print("-" * 60)
            
            callbacks = []
            if hp.get("Activate Early Stopping", False):
                callback_early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss' if np.shape(xval)[0]>0 else 'loss', patience=3, restore_best_weights=True)
                callbacks.append(callback_early_stopping)

            validation_data = (xval, yval) if np.shape(xval)[0] > 0 else None
            
            model.fit(xapp, yapp, 
                      epochs=hp["Number of epochs"], 
                      validation_data=validation_data,
                      callbacks=callbacks,
                      verbose=1) # Mettre à 0 pour moins de logs

            train_time = time.time() - start_time
            pred_app = model.predict(xapp)

            if out_ind == 1:
                ypreda = (pred_app >= 0.5).astype(int).flatten()
            else:
                ypreda = np.argmax(pred_app, axis=1)

            if np.shape(xval)[0] > 0:
                pred_val = model.predict(xval)
                if out_ind == 1:
                    ypredv = (pred_val >= 0.5).astype(int).flatten()
                else:
                    ypredv = np.argmax(pred_val, axis=1)

            if np.shape(xtest)[0] > 0:
                pred_test = model.predict(xtest)
                if out_ind == 1:
                    ypredt = (pred_test >= 0.5).astype(int).flatten()
                else:
                    ypredt = np.argmax(pred_test, axis=1)

            def convert_labels(y):
                if y.size == 0: return y
                if y.ndim > 1 and y.shape[1] > 1:
                    return np.argmax(y, axis=1)
                else:
                    return y.flatten() if y.ndim > 1 else y

            yapp_final = convert_labels(yapp)
            yval_final = convert_labels(yval)
            ytest_final = convert_labels(ytest)
            
            if np.shape(xval)[0]>0 and np.shape(xtest)[0]>0:
                sc = self.class_report_train_val_test(ypreda, yapp_final, ypredv, yval_final, ypredt, ytest_final, item)
                
            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]>0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredt, ytest_final, item)

            elif np.shape(xval)[0]>0 and np.shape(xtest)[0]==0: 
                sc = self.class_report_train_test(ypreda, yapp_final, ypredv, yval_final, item) # Correction: devrait être class_report_train_val

            elif np.shape(xval)[0]==0 and np.shape(xtest)[0]==0:             
                sc = self.class_report_train(ypreda, yapp_final, item)

            sc["time-train"] = round(train_time, 8)
            df_metrics = pd.concat([df_metrics, sc], ignore_index=True)

        df_metrics.insert(0, 'Model ID', list(np.repeat(simulation, np.shape(df_metrics)[0], axis=0)))
        return df_metrics 
    
    #==================================================================================================================================================================
    #=========================================== Tab Transformers By Keras ===========================================================================================
    #==================================================================================================================================================================
 
 
    def autoencoder_classifier(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params):
        df_metrics = pd.DataFrame()
        local_dict = clf_params
        if any(key.startswith("model") for key in local_dict):
          pass 
        else:
            local_dict = {"model": local_dict}
        input_dim = xapp.shape[1]
        output_classes = len(np.unique(yapp))
        for n_item, item in enumerate(local_dict):
            try:
                config = local_dict[item]
                hp = config["hp_config"]
                hp = {key: value[0] for key, value in hp.items()}
                lc = config['layers_config']
                
                encoder_layers = []
                for i in range(len(lc)):
                    nodes = lc[i]["Number of Nodes"][0] if isinstance(lc[i]["Number of Nodes"], list) else lc[i]["Number of Nodes"]
                    encoder_layers.append(nodes)
                
                bottleneck_size = encoder_layers[-1]
                
                decoder_layers = []
                for i in range(len(encoder_layers)-2, -1, -1):  #  
                    decoder_layers.append(encoder_layers[i])
                # Add output layer with input dimension
                decoder_layers.append(input_dim)
                
                # Build the model
                inputs = tf.keras.Input(shape=(input_dim,))
                
                # Encoder
                x = inputs
                for i, nodes in enumerate(encoder_layers):
                    activation = lc[i]["Activation Function"][0].lower() if isinstance(lc[i]["Activation Function"], list) else lc[i]["Activation Function"].lower()
                    x = Dense(nodes, 
                            activation=activation, 
                            kernel_initializer=tf.keras.initializers.RandomUniform(seed=8080))(x)
                    if float(hp['Drop ratio']) > 0:
                        x = Dropout(float(hp['Drop ratio']), seed=8080)(x)
                
                # Bottleneck representation
                bottleneck = x
                
                # Decoder
                for i, nodes in enumerate(decoder_layers):

                    activation = "sigmoid" if i == len(decoder_layers) - 1 else "relu"
                    x = Dense(nodes, 
                            activation=activation, 
                            kernel_initializer=tf.keras.initializers.RandomUniform(seed=8080))(x)
                    if float(hp['Drop ratio']) > 0 and i < len(decoder_layers) - 1:  
                        x = Dropout(float(hp['Drop ratio']), seed=8080)(x)
                
                # Reconstruction output
                reconstruction = x
                
 
                if output_classes == 2:
                    classification = Dense(1,  
                                        activation="sigmoid",
                                        kernel_initializer=tf.keras.initializers.RandomUniform(seed=8080))(bottleneck)
                else:
                    classification = Dense(output_classes, 
                                        activation="softmax",
                                        kernel_initializer=tf.keras.initializers.RandomUniform(seed=8080))(bottleneck)
                
                # Create models
                autoencoder = tf.keras.Model(inputs, reconstruction)
                classifier = tf.keras.Model(inputs, classification)
                
                # Train autoencoder
                start_time = time.time()
                print(f"Training autoencoder for {item}...")
                autoencoder.compile(
                    optimizer=self.optimizer_func(hp["Optimizer"], hp["Learning rate"]),
                    loss='mse'
                )
                
                if hp["Activate Early Stopping"]:
                    callback = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=3)
                    autoencoder.fit(xapp, xapp, epochs=hp["Number of epochs"], 
                                batch_size=hp.get("Batch size", 32),
                                callbacks=[callback],
                                verbose=1)
                else:
                    autoencoder.fit(xapp, xapp, epochs=hp["Number of epochs"], 
                                batch_size=hp.get("Batch size", 32),
                                verbose=1)
                
                # Train classifier
                print(f"Training classifier for {item}...")
                classifier.compile(
                    optimizer=self.optimizer_func(hp["Optimizer"], hp["Learning rate"]),
                    loss=hp["Loss function"],  # Use the loss function specified in config
                    metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
                )
                
                classifier.fit(xapp, yapp, epochs=hp["Number of epochs"], 
                            batch_size=hp.get("Batch size", 32),
                            verbose=1)
                
                train_time = time.time() - start_time
                
                 
                pred_app = classifier.predict(xapp)
                ypreda = np.argmax(pred_app, axis=1) if output_classes > 2 else np.where(pred_app >= 0.5, 1, 0)
                
                
                if xval is not None and np.shape(xval)[0] > 0:
                    pred_val = classifier.predict(xval)
                    ypredv = np.argmax(pred_val, axis=1) if output_classes > 2 else np.where(pred_val >= 0.5, 1, 0)
                else:
                    ypredv = None
                
                 
                if xtest is not None and np.shape(xtest)[0] > 0:
                    pred_test = classifier.predict(xtest)
                    ypredt = np.argmax(pred_test, axis=1) if output_classes > 2 else np.where(pred_test >= 0.5, 1, 0)
                else:
                    ypredt = None
                
                 
                if ypredv is not None and ypredt is not None:
                    sc = self.class_report_train_val_test(ypreda, yapp, ypredv, yval, ypredt, ytest, item)
                elif ypredv is None and ypredt is not None:
                    sc = self.class_report_train_test(ypreda, yapp, ypredt, ytest, item)
                elif ypredv is not None and ypredt is None:
                    sc = self.class_report_train_test(ypreda, yapp, ypredv, yval, item)
                else:
                    sc = self.class_report_train(ypreda, yapp, item)
                
                sc["time-train"] = round(train_time, 8)
                sc["bottleneck_size"] = bottleneck_size
                df_metrics = pd.concat([df_metrics, sc], ignore_index=True)
                
            except Exception as e:
                print(f"Error in model {item}: {str(e)}")
                import traceback
                traceback.print_exc()
        
        if not df_metrics.empty:
            df_metrics.insert(0, 'Model ID', list(np.repeat(simulation, np.shape(df_metrics)[0], axis=0)))
        
        
        return df_metrics
    
    """
        TabPFN
        un modèle révolutionnaire basé sur des Transformers entraînés par méta-apprentissage :
        Il simule un très grand nombre de classifieurs bayésiens optimaux en amont, puis apprend à approximer leur comportement.
        Lors de l'inférence, il fait une prédiction en un seul forward pass, sans aucun entraînement.
        Très efficace pour les petits jeux de données tabulaires.
    """

    def tabpfn_model(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params = None):

        if xapp.ndim == 3 and xapp.shape[2] == 1:
            xapp = xapp.squeeze(-1)
        if xval is not None and xval.ndim == 3 and xval.shape[2] == 1:
            xval = xval.squeeze(-1)
        if xtest is not None and xtest.ndim == 3 and xtest.shape[2] == 1:
            xtest = xtest.squeeze(-1)
        df_metrics = pd.DataFrame()

        clf = TabPFNClassifier(device="cuda" if torch.cuda.is_available() else "cpu")
        
        start_time = time.time()
        clf.fit(xapp, yapp)

        # Predict on train set
        ypreda = clf.predict(xapp)

        if xval.shape[0] > 0:
            ypredv = clf.predict(xval)

        if xtest.shape[0] > 0:
            ypredt = clf.predict(xtest)

        train_time = time.time() - start_time

        # Gather metrics using your existing reporting functions
        if xval.shape[0] > 0 and xtest.shape[0] > 0:
            sc = self.class_report_train_val_test(ypreda, yapp, ypredv, yval, ypredt, ytest, "TabPFN")
        elif xval.shape[0] == 0 and xtest.shape[0] > 0:
            sc = self.class_report_train_test(ypreda, yapp, ypredt, ytest, "TabPFN")
        elif xval.shape[0] > 0 and xtest.shape[0] == 0:
            sc = self.class_report_train_test(ypreda, yapp, ypredv, yval, "TabPFN")
        else:
            sc = self.class_report_train(ypreda, yapp, "TabPFN")

        sc["time-train"] = round(train_time, 8)

        df_metrics = pd.concat([df_metrics, sc], ignore_index=True)
        df_metrics.insert(0, 'Model ID', [simulation] * df_metrics.shape[0])

        print(df_metrics)
        return df_metrics

    """
    Wide & Deep combine deux types de réseaux : une partie wide et une partie deep.
    La composante wide est un modèle linéaire enrichi par des croisements de features manuels (feature crosses), 
    ce qui permet de capturer des associations mémorisées directement. La partie deep est un réseau de neurones classique (MLP), 
    capable de généraliser à partir de représentations complexes apprises automatiquement. En les combinant, 
    le modèle bénéficie à la fois de la capacité de mémorisation (via la partie wide) et de généralisation (via la partie deep).
    """

    def wide_and_deep_model(self, simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params):
        df_metrics = pd.DataFrame()
        local_dict= clf_params
        if any(key.startswith("model") for key in local_dict):
            pass
        else:
            local_dict = {"model": local_dict}
        for n_item, item in enumerate(local_dict):
            config = local_dict[item]
            hp = config["hp_config"]
        
            input_dim = xapp.shape[1]

        deep_layers = hp.get("deep_layers", [128, 64, 32])
        dropout_rate = hp.get("Dropout", 0.3)
        learning_rate = hp.get("Learning rate", 0.001)
        epochs = hp.get("Number of epochs", 10)
        early_stopping = hp.get("Activate Early Stopping", False)
         

        #
        input_layer = Input(shape=(input_dim,))

        # 
        wide = Dense(1, activation=None)(input_layer)

        # 
        deep = input_layer
        for units in deep_layers:
            deep = Dense(units, activation='relu')(deep)
            deep = Dropout(dropout_rate)(deep)

        # Concatenate wide + deep
        combined = Concatenate()([wide, deep])
        output = Dense(1, activation='sigmoid')(combined)

        # Model compile
        model = Model(inputs=input_layer, outputs=output)
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=BinaryCrossentropy(),
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )

        # 
        start_time = time.time()
        callbacks = []

        if early_stopping:
            callbacks.append(tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5))

        model.fit(xapp, yapp, validation_data=(xval, yval), epochs=epochs, callbacks=callbacks, verbose=0)
        train_time = time.time() - start_time

        # 
        ypreda = np.where(model.predict(xapp) >= 0.5, 1, 0)
        ypredv = np.where(model.predict(xval) >= 0.5, 1, 0) if xval.shape[0] > 0 else None
        ypredt = np.where(model.predict(xtest) >= 0.5, 1, 0) if xtest.shape[0] > 0 else None

        # 
        if xval.shape[0] > 0 and xtest.shape[0] > 0:
            sc = self.class_report_train_val_test(ypreda, yapp, ypredv, yval, ypredt, ytest, "WideDeep")
        elif xval.shape[0] == 0 and xtest.shape[0] > 0:
            sc = self.class_report_train_test(ypreda, yapp, ypredt, ytest, "WideDeep")
        elif xval.shape[0] > 0 and xtest.shape[0] == 0:
            sc = self.class_report_train_test(ypreda, yapp, ypredv, yval, "WideDeep")
        else:
            sc = self.class_report_train(ypreda, yapp, "WideDeep")

        sc["time-train"] = round(train_time, 8)
        df_metrics = pd.concat([df_metrics, sc], ignore_index=True)
        df_metrics.insert(0, 'Model ID', [simulation] * df_metrics.shape[0])

        print(df_metrics)
        return df_metrics
           
 
    #===================== PYTORCH TABULAR =============================================
    #===================================================================================
  
    def _prepare_data(self, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, categorical_cols=None):
        """Prépare les données pour PyTorch Tabular avec support multiclasse"""
        if categorical_cols is None:
            categorical_cols = []
            
        # Squeeze si nécessaire
        if xapp.ndim == 3 and xapp.shape[2] == 1:
            xapp = xapp.squeeze(-1)

        if xval is not None and xval.ndim == 3 and xval.shape[2] == 1:
            xval = xval.squeeze(-1)

        if xtest is not None and xtest.ndim == 3 and xtest.shape[2] == 1:
            xtest = xtest.squeeze(-1)

        print("After squeezing:")
        print("X_train shape:", xapp.shape)
        if xval is not None:
            print("X_valid shape:", xval.shape)
        
        # Déterminer les colonnes
        continuous_cols = [f"feature_{i}" for i in range(xapp.shape[1]) if f"feature_{i}" not in categorical_cols]
        all_feature_cols = categorical_cols + continuous_cols
        
        # Fonction pour traiter les targets (one-hot ou labels)
        def process_target(y):
            if y.ndim == 2 and y.shape[1] > 1:  # One-hot encodé
                # Convertir one-hot en labels
                return np.argmax(y, axis=1)
            else:  # Déjà en format labels
                return y.flatten() if y.ndim > 1 else y
        
        # Convertir en DataFrames
        train_df = pd.DataFrame(xapp, columns=all_feature_cols)
        train_df['target'] = process_target(yapp)
        
        if xval is not None and np.shape(xval)[0] > 0:
            val_df = pd.DataFrame(xval, columns=all_feature_cols)
            val_df['target'] = process_target(yval)
        else:
            val_df = None
            
        if xtest is not None and np.shape(xtest)[0] > 0:
            test_df = pd.DataFrame(xtest, columns=all_feature_cols)
            test_df['target'] = process_target(ytest)
        else:
            test_df = None
            
        return train_df, val_df, test_df, categorical_cols, continuous_cols
    
    def _get_autoint_config(self, hp):
        """Configuration pour le modèle AutoInt"""
        return AutoIntConfig(
            task="classification",
            layers=eval(hp.get("Layers", "[64, 32]")), 
            embedding_dim=int(hp.get("Attention Dim", 32)),
            num_heads=int(hp.get("Attention Heads", 4)),

            attn_dropouts=float(hp.get("Dropout", 0.1)),
            activation=hp.get("Activation Function", "ReLU"),
            dropout=float(hp.get("Dropout", 0.1)),
            seed=int(hp.get("Seed", 42)),
            learning_rate=float(hp.get("Learning rate", 0.001))
        )
    
    def _get_gate_config(self, hp):
        """Configuration pour le modèle GATE""" 
        return GatedAdditiveTreeEnsembleConfig(
            task="classification",
            gflu_stages=int(hp.get("Number of Layers", 2)),
            num_trees=int(hp.get("Number of Trees", 20)),
            tree_depth=int(hp.get("Tree Depth", 5)),
            
            tree_dropout=float(hp.get("Input Dropout", 0.0)),
            learning_rate=float(hp.get("Learning rate", 0.01)),
            loss= hp.get("Loss Function", "CrossEntropyLoss"),
        )

    def _get_danet_config(self, hp):
        """Configuration pour le modèle DANet"""
        return DANetConfig(
            task="classification",
            n_layers =int(hp.get("Number of Layers", 8)),
 
            k = int(hp.get("k", 2)),
            embedding_dropout= float(hp.get("Dropout", 0.0)),
            dropout_rate= float(hp.get("Dropout Rate", 0.1)),
            seed=int(hp.get("Seed", 42)),
            learning_rate=float(hp.get("Learning rate", 0.001)),
            loss= hp.get("Loss Function", "CrossEntropyLoss"),
        )
   
   # Category Embedding Model (Multi Layer Perceptron)
    def _get_categoryembedding_config(self, hp):
        """Configuration pour le modèle CategoryEmbedding"""
        return CategoryEmbeddingModelConfig(
            task="classification",
            layers=str(hp.get("Layers", "128-64-32")),
            activation=hp.get("Activation", "ReLU"),
            dropout= float(hp.get("Dropout", 0.0)),
            initialization= hp.get("Initializer", "kaiming"), 
            learning_rate=float(hp.get("Learning rate", 0.001)),
            loss= hp.get("Loss Function", "CrossEntropyLoss"),
        )    
    
    def _get_gandalf_config(self, hp):
        """Configuration pour le modèle Gandalf"""
        return GANDALFConfig(
            task="classification",
            gflu_stages=int(hp.get("Number of Layers", 6)),
            gflu_dropout=float(hp.get("Dropout", 0.0)),
            learning_rate=float(hp.get("Learning rate", 0.01)),
            loss= hp.get("Loss Function", "CrossEntropyLoss"),
             
        )

    def _get_node_config(self, hp):
        """Configuration pour le modèle NODE"""
        return NodeConfig(
            task="classification",
            num_layers=int(hp.get("Number of Layers", 2)),
            num_trees=int(hp.get("Number of Trees", 20)),
            depth=int(hp.get("Tree Depth", 5)),
            learning_rate=float(hp.get("Learning rate", 0.01)),
            loss= hp.get("Loss Function", "CrossEntropyLoss"),
             
             

        )
            
    def _get_fttransformer_config(self, hp):
        """Configuration pour le modèle FTTransformer"""
        return FTTransformerConfig(
            task ="classification",
            input_embed_dim = int(hp.get("Input Embed Dim", 32)),
            embedding_bias= bool(hp.get("Embedding Bias", True)),
            attn_feature_importance= bool(hp.get("Attention Feature Importance", True)),
            num_heads= int(hp.get("Attention Heads", 8)),
            num_attn_blocks= int(hp.get("Attention Blocks", 6)),
            attn_dropout= float(hp.get("Attention Dropout", 0.1)),
            ff_dropout= float(hp.get("Feed Forward Dropout", 0.1)),
            ff_hidden_multiplier= int(hp.get("Feed Forward Hidden Multiplier", 4)),
            learning_rate= float(hp.get("Learning Rate", 1e-3)),
            loss= hp.get("Loss Function", "CrossEntropyLoss"),


        )

    def _get_tabnet_config(self, hp):
        """Configuration pour le modèle TabNet"""
        return TabNetModelConfig(
            task="classification",
            n_d=int(hp.get("N_d", 8)),
            n_a=int(hp.get("N_a", 8)),
            n_steps=int(hp.get("N_steps", 3)),
            gamma=float(hp.get("Gamma", 1.3)),
            n_independent=int(hp.get("N_independent", 2)),
            n_shared=int(hp.get("N_shared", 2)),
            embedding_dropout=float(hp.get("Embedding Dropout", 0.0)),
            learning_rate=float(hp.get("Learning Rate", 0.02)),
            loss= hp.get("Loss Function", "CrossEntropyLoss"),


        )
   
    def _get_tabtransformer_config(self, hp):
        """Configuration pour le modèle TabTransformer"""
        return TabTransformerConfig(
            task="classification",
            input_embed_dim= int(hp.get("Input Embed Dim", 32)),
            embedding_bias= bool(hp.get("Embedding Bias", True)),
            share_embedding= bool(hp.get("Share Embedding", True)),
            share_embedding_strategy= hp.get("share_embedding_strategy", "fraction"),
            shared_embedding_fraction= float(hp.get("shared_embedding_fraction", 0.25)),
            num_heads= int(hp.get("Attention Heads", 8)),
            num_attn_blocks= int(hp.get("Attention Blocks", 6)),
            attn_dropout= float(hp.get("Attention Dropout", 0.1)),
            embedding_initialization= hp.get("embedding_initialization", "kaiming_uniform"),
            learning_rate= float(hp.get("Learning Rate", 1e-3)),
            
            transformer_activation= hp.get("Transformer Activation", "GEGLU"),
            loss= hp.get("Loss Function", "CrossEntropyLoss"),

        )


 

    
    def train_model(self, model_type, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None,clf_params=None, categorical_cols=None):
    
        memory = Memory()

        df_metrics = pd.DataFrame()
        local_dict = clf_params if clf_params is not None else {}
        if any(key.startswith("model") for key in local_dict):
            pass 
        else:
            local_dict = {"model": local_dict}
        
        if model_type not in self.model_configs:
            raise ValueError(f"Type de modèle non pris en charge: {model_type}. Les types disponibles sont: {list(self.model_configs.keys())}")
        
        # Déterminer le nombre de classes
        def get_num_classes(y):
            if y.ndim == 2 and y.shape[1] > 1:  # One-hot encodé
                return y.shape[1]
            else:  # Labels
                return len(np.unique(y.flatten() if y.ndim > 1 else y))
        
        num_classes = get_num_classes(yapp)
        is_multiclass = num_classes > 2
        
        print(f"Nombre de classes détecté: {num_classes}")
        print(f"Classification multiclasse: {is_multiclass}")
        
        train_df, val_df, test_df, cat_cols, cont_cols = self._prepare_data(
            xapp, yapp, xval, yval, xtest, ytest, categorical_cols
        )
        
        for n_item, item in enumerate(local_dict):
            config = local_dict[item]
            hp = config["hp_config"]
            print("just before hp")
            pprint(hp)

            model_config_func = self.model_configs[model_type]
            model_config = model_config_func(hp)

            
            print(f"\nProcessing item: {item} with model type: {model_type}")
            print(f"Initial Hyperparameters (hp):")
            pprint(hp)           
            
            # Configuration des données
            data_config = DataConfig(
                target=['target'],
                continuous_cols=cont_cols,
                categorical_cols=cat_cols,           
            )
      
            # Configuration de l'optimiseur
            optimizer_config = OptimizerConfig(
                optimizer=hp.get("Optimizer", "Adam"),
                
            )

            batch_size = int(hp.get("Batch Size", 256))
            
            trainer_config = TrainerConfig(
                batch_size=min(batch_size, len(train_df)),          
                max_epochs=int(hp.get("Number of epochs", 50)),
                early_stopping="valid_loss" if hp.get("Activate Early Stopping", True) else None,
                early_stopping_patience=int(hp.get("Patience", 3)) if hp.get("Activate Early Stopping", True) else int(hp.get("Number of epochs", 100)),
                checkpoints= "valid_loss" if val_df is not None else None,
                checkpoints_mode="min",
                load_best=True if val_df is not None else False,
                progress_bar="simple",
                
            )
            

            
            torch.manual_seed(int(hp.get("Seed", 8080)))
            start_time = time.time()
            
            tabular_model = TabularModel(
                data_config=data_config,
                model_config=model_config,
                optimizer_config=optimizer_config,
                trainer_config=trainer_config
            )

            
            optimize_model = hp.get("optimize_model", False)
            strategy = hp.get("Strategy", "random_search")
            n_trials = int(hp.get("Number of Trials", 10))

            if optimize_model:
                print(f"Hyperparameter tuning enabled for {model_type}.")
                if model_type not in memory.model_search_spaces:
                    print(f"Warning: No search space defined for {model_type}. Skipping tuning.")
                elif val_df is None or len(val_df) == 0:
                    print("Warning: Validation data is required for tuning but not provided. Skipping tuning.")
                else:
                    search_spaces = memory.model_search_spaces[model_type]

                tuner = TabularModelTuner(
                    data_config=data_config,
                    model_config=[model_config],
                    optimizer_config=optimizer_config,
                    trainer_config=trainer_config

                ) 

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    tuner_df = tuner.tune(
                        train=train_df,
                        validation=val_df,
                        search_space=search_spaces,
                        strategy=strategy, 
                        n_trials=n_trials, 
                        
                        metric="accuracy",
                        mode="max",
                        progress_bar=True,
                        verbose=True  
                    )
                print("Best hyperparameters found:")
 
                    
                
 
            # Entraînement du modèle
            if val_df is not None:
                tabular_model.fit(train=train_df, validation=val_df)
            else:
                tabular_model.fit(train=train_df)
            
            train_time = time.time() - start_time
            print(f"Training Time: {train_time:.2f} seconds")
            
            
            # Fonction pour traiter les prédictions
            def process_predictions(preds, dataset_name=""):
                print(f"Processing {dataset_name} predictions:")
                print(f"Type: {type(preds)}")
                
                if isinstance(preds, pd.DataFrame):
                    print(f"DataFrame columns: {preds.columns.tolist()}")
                    if 'target_prediction' in preds.columns:
                        return preds['target_prediction'].values
                    elif 'prediction' in preds.columns:
                        return preds['prediction'].values
                    else:
                        raise KeyError(f"DataFrame prediction missing expected prediction column. Columns: {preds.columns}")
                        
                elif isinstance(preds, np.ndarray):
                    print(f"Array shape: {preds.shape}")
                    
                    if is_multiclass:
                         
                        if preds.ndim == 2 and preds.shape[1] == num_classes:
                            
                            probs = torch.softmax(torch.tensor(preds), dim=1).numpy()
                            return np.argmax(probs, axis=1)
                        elif preds.ndim == 1:
                             
                            return preds.astype(int)
                        else:
                            raise ValueError(f"Unexpected array shape for multiclass: {preds.shape}")
                    else:
                         
                        if preds.ndim > 1 and preds.shape[1] > 1:
                            probs = torch.softmax(torch.tensor(preds), dim=1)[:, 1].numpy()
                            return np.where(probs >= 0.5, 1, 0)
                        elif preds.ndim == 1 or preds.shape[1] == 1:
                            probs = torch.sigmoid(torch.tensor(preds)).numpy().flatten()
                            return np.where(probs >= 0.5, 1, 0)
                        else:
                            raise ValueError(f"Unexpected numpy array shape: {preds.shape}")
                else:
                    raise TypeError(f"Unexpected prediction format: {type(preds)}")

            # Prédictions sur les données d'entraînement
            train_preds = tabular_model.predict(train_df)
            ypreda = process_predictions(train_preds, "train")

            # Prédictions sur les données de validation
            ypredv = None
            if val_df is not None and len(val_df) > 0:
                val_preds = tabular_model.predict(val_df)
                ypredv = process_predictions(val_preds, "validation")

            # Prédictions sur les données de test
            ypredt = None
            if test_df is not None and len(test_df) > 0:
                test_preds = tabular_model.predict(test_df)
                ypredt = process_predictions(test_preds, "test")

            # Préparer les vraies étiquettes (convertir one-hot si nécessaire)
            def get_true_labels(y):
                if y.ndim == 2 and y.shape[1] > 1:  # One-hot encodé
                    return np.argmax(y, axis=1)
                else:  # Déjà en format labels
                    return y.flatten() if y.ndim > 1 else y

            yapp_labels = get_true_labels(yapp)
            yval_labels = get_true_labels(yval) if yval is not None else None
            ytest_labels = get_true_labels(ytest) if ytest is not None else None
            
            # Classification report
            if val_df is not None and len(val_df) > 0 and test_df is not None and len(test_df) > 0:
                sc = self.class_report_train_val_test(ypreda, yapp_labels, ypredv, yval_labels, ypredt, ytest_labels, item)
            elif val_df is None and test_df is not None and len(test_df) > 0:
                sc = self.class_report_train_test(ypreda, yapp_labels, ypredt, ytest_labels, item)
            elif val_df is not None and len(val_df) > 0 and (test_df is None or len(test_df) == 0):
                sc = self.class_report_train_test(ypreda, yapp_labels, ypredv, yval_labels, item)
            else:
                sc = self.class_report_train(ypreda, yapp_labels, item)
            
            sc["time-train"] = round(train_time, 8)
            sc["model-type"] = model_type
            sc["num-classes"] = num_classes
            df_metrics = pd.concat([df_metrics, sc], ignore_index=True)
        
        df_metrics.insert(0, 'Model ID', list(np.repeat(simulation, np.shape(df_metrics)[0], axis=0)))
        
        return df_metrics


    """
    AutoInt
    AutoInt Automatic Feature Interaction Learning via Self-Attentive Neural Networks
    est un modèle de réseau neuronal conçu pour les données tabulaires, qui apprend automatiquement les interactions entre caractéristiques 
    à l aide d un mécanisme d auto-attention (self-attention), inspiré des Transformers"""

    def autoint_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None, categorical_cols=None):
        
        return self.train_model("AutoInt", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params, categorical_cols)
     
    """
    GATE (Gated Additive Trees Ensemble)
    est un modèle hybride qui combine des arbres de décision différentiables avec un mécanisme de gating inspiré des réseaux neuronaux.
    Plutôt que de simplement additionner les sorties des arbres comme dans les méthodes classiques (ex. XGBoost), GATE utilise un petit réseau neuronal pour pondérer
    dynamiquement les contributions de chaque arbre en fonction de l entrée. Ce mécanisme permet au modèle de mieux s adapter aux données et de capturer des interactions 
    complexes entre les caractéristiques
    """

    def gate_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None, categorical_cols=None):
       
        return self.train_model("GATE", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params, categorical_cols)
   
    """
    GANDALF
    Gated Adaptive Network for Deep Automated Learning of Features for Tabular Data
    conçu pour répondre aux particularités uniques de ces données, comme l hétérogénéité des types de variables (catégorielles, numériques), 
    la faible dimension spatiale, et l'absence de structure locale comme dans les images. Contrairement aux réseaux neuronaux classiques souvent peu efficaces 
    sur les données tabulaires, GANet introduit une architecture adaptative à portes (gates) qui sélectionne dynamiquement les caractéristiques les plus pertinentes 
    pour chaque couche du réseau. Cela permet au modèle de s adapter automatiquement à la structure des données, en apprenant des interactions complexes entre les colonnes 
    tout en évitant le sur-apprentissage. Le mécanisme de "gating" agit comme un filtre intelligent qui contrôle quelles informations sont transmises à travers le réseau,
    ce qui améliore l'expressivité du modèle sans augmenter excessivement sa complexité
    """

    def gandalf_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None):
         
        return self.train_model("GANDALF", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params)
    
    """"
    NODE 
    est un modèle hybride qui combine la puissance des arbres de décision avec les capacités d optimisation du deep learning.
    Il repose sur un ensemble d arbres dits oblivious, où tous les nœuds à un même niveau utilisent la même feature et le même seuil pour effectuer leur split.
    Contrairement aux arbres classiques, ces splits sont différentiables grâce à des fonctions continues (comme sigmoid), 
    ce qui permet à NODE d être entraîné de bout en bout avec la descente de gradient, comme dans les réseaux de neurones. 
    Cela permet d avoir un modèle interprétable comme un ensemble d arbres, tout en tirant parti de l optimisation efficace du deep learning.
    """

    def node_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None):
         
        return self.train_model("NODE", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params)
    
    """
    FT-Transformer 
    est une adaptation des architectures Transformer, connues dans le traitement du langage naturel, à des données tabulaires. 
    L idée principale est de représenter chaque feature (qu elle soit numérique ou catégorielle) comme un vecteur (token), 
    puis d appliquer un encodeur Transformer sur cet ensemble de tokens. Grâce au mécanisme d attention,
    le modèle apprend à capturer les dépendances complexes entre les features, même si elles ne sont pas explicitement corrélées.
    """

    def ft_transformer_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None):
       
        return self.train_model("FTTransformer", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params)
    
    """
    Tabnet
    basé sur un mécanisme d attention séquentielle.
    Chaque étape sélectionne dynamiquement les caractéristiques les plus pertinentes via un mask d attention.
    Les données sont ensuite transformées et propagées à l étape suivante. Cela permet d extraire des représentations plus explicables et efficaces.
    """

    def tabnet_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None):
  
        return self.train_model("TabNet", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params)

    """
    TabTransformer  
    adapte les transformers (comme BERT) aux données tabulaires :
    Les features catégorielles sont encodées via des embeddings.
    Un bloc Transformer applique une auto-attention sur ces embeddings pour apprendre les interactions entre les variables.
    Les embeddings transformés sont ensuite concaténés aux variables numériques et passés dans un MLP.
    """

    def tabtransformer_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None):
         
        return self.train_model("TabTransformer", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params)
   

    def danet_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None, categorical_cols=None):
       
        return self.train_model("DANet", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params, categorical_cols)


    def categoryembedding_model(self, simulation, xapp, yapp, xval=None, yval=None, xtest=None, ytest=None, clf_params=None):
        
        return self.train_model("CategoryEmbedding", simulation, xapp, yapp, xval, yval, xtest, ytest, clf_params)
    


    #===================================================================================
    #===================== OPTIMIZING THE MODEL BY keras Tuner =========================
    #===================================================================================
    #======= BayesianOptimization ======================================================
    
 
    def get_build_fn(self, model_name):
        
        if model_name == "MLP":
            return self._build_mlp_model
        elif model_name == "CNN":
            return self._build_cnn_model
        elif model_name == "LSTM":
            return self._build_lstm_model
        elif model_name == "RNN":
            return self._build_rnn_model
        elif model_name == "Autoencoder":
            return self._build_autoencoder_model
        elif model_name == "Wide and Deep":
            return self._build_wide_and_deep_model
        
        else:
            raise ValueError(f"Unsupported model_name for optimization: {model_name}")

    def _run_generic_optimizer(self, model_name, tuner_instance, tuner_name_str, max_epochs=50):
         
        print(f"\n=== Starting {tuner_name_str} Optimization for {model_name} ===")

        try:
            xapp = self.datasets_register["xdata_app"][:]
            yapp = self.datasets_register["ydata_app"][:]
            xval = self.datasets_register["xdata_val"]
            yval = self.datasets_register["ydata_val"]
            xtest = self.datasets_register["xdata_test"]
            ytest = self.datasets_register["ydata_test"]
            print("Data loaded for optimization.")
        except KeyError as e:
            print(f"Error loading data: Missing key {e} in datasets_register.")
            return None, None
        except Exception as e:
            print(f"Error loading data: {e}")
            return None, None
 

        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        ]

        print(f"Starting search with {tuner_name_str} tuner...")
        search_start_time = time.time()
        tuner_instance.search(xapp, yapp, epochs=max_epochs, validation_data=(xval, yval), callbacks=callbacks, verbose=1)
        search_duration = time.time() - search_start_time
        print(f"Search completed in {search_duration:.2f} seconds.")

        optimization_summary_dict = {}
        optimization_summary_dict['search_duration_seconds'] = search_duration
        optimization_summary_dict['tuner_type'] = tuner_name_str

        try:
            best_hps = tuner_instance.get_best_hyperparameters(num_trials=1)[0]
            optimization_summary_dict['best_hyperparameters'] = best_hps.values

            best_model = tuner_instance.get_best_models(num_models=1)[0]

            print(f"Evaluating best model on test set. X_test shape: {xtest.shape}, Y_test shape: {ytest.shape}")
            
 
            eval_results = best_model.evaluate(xtest, ytest, verbose=0)

            if isinstance(eval_results, list) and len(eval_results) >= 2:
                test_loss = eval_results[0]
                test_acc = eval_results[1]
                 
                test_prec = eval_results[2] if len(eval_results) > 2 else None
                test_rec = eval_results[3] if len(eval_results) > 3 else None
            elif isinstance(eval_results, float):  
                test_loss = eval_results
                test_acc, test_prec, test_rec = None, None, None
            else:
                print(f"Warning: Unexpected evaluation result format: {eval_results}")
                test_loss, test_acc, test_prec, test_rec = None, None, None, None


            optimization_summary_dict['test_set_results'] = {
                'loss': test_loss,
                'accuracy': test_acc,
                'precision': test_prec,
                'recall': test_rec
            }
            print(f"Best model evaluation: Loss={test_loss}, Acc={test_acc}, Prec={test_prec}, Rec={test_rec}")

        except Exception as e:
            print(f"Error during post-search processing (getting best HPs/model or evaluation): {e}")
             
            return optimization_summary_dict, tuner_instance  

        return optimization_summary_dict, tuner_instance
   
    def hyperbandOptimizer(self, model_name, n_trials, max_epochs=50):
        """Runs hyperparameter optimization using Hyperband."""
        build_fn = self.get_build_fn(model_name)
        
            
        tuner_instantiation_start_time = time.time()
        tuner_hyperband = kt.Hyperband(
            hypermodel=build_fn,
            objective=kt.Objective("val_accuracy", direction="max"),
            seed=None,
            max_epochs=max_epochs, # 
            hyperparameters=None,
            tune_new_entries=True,
            allow_new_entries=True,
            max_retries_per_trial=0,
            max_consecutive_failed_trials=3,
            overwrite=True,   
        )
        tuner_instantiation_time = time.time() - tuner_instantiation_start_time
        print(f"Hyperband tuner instantiated in {tuner_instantiation_time:.2f}s.")

        # Pass the instantiated tuner to the generic logic
        summary, tuner = self._run_generic_optimizer(model_name, tuner_hyperband, "Hyperband", max_epochs)
        if summary:
            summary['tuner_instantiation_seconds'] = tuner_instantiation_time
        return summary, tuner

    def bayesianOptimizer(self, model_name, n_trials, max_epochs=50):
        """Runs hyperparameter optimization using Bayesian Optimization."""
        build_fn = self.get_build_fn(model_name)

        tuner_instantiation_start_time = time.time()
        tuner_bayes = kt.BayesianOptimization(
            hypermodel=build_fn,
            objective=kt.Objective("val_accuracy", direction="max"), 
            num_initial_points=None, 
            alpha=0.0001,  
            beta=2.6,  
            seed=None,
            hyperparameters=None,
            tune_new_entries=True,
            allow_new_entries=True,
            max_retries_per_trial=0,
            max_consecutive_failed_trials=3,
            overwrite=True,
            max_trials=n_trials,
             #  

        )
        tuner_instantiation_time = time.time() - tuner_instantiation_start_time
        print(f"Bayesian tuner instantiated in {tuner_instantiation_time:.2f}s.")

          
        summary, tuner = self._run_generic_optimizer(model_name, tuner_bayes, "BayesianOptimization", max_epochs)
        if summary:
            summary['tuner_instantiation_seconds'] = tuner_instantiation_time
        return summary, tuner

    def randomOptimizer(self, model_name, n_trials, max_epochs=50):
        """Runs hyperparameter optimization using Random Search."""
        build_fn = self.get_build_fn(model_name)

        tuner_instantiation_start_time = time.time()
        tuner_random = kt.RandomSearch(
            hypermodel=build_fn,
            objective=kt.Objective("val_accuracy", direction="max"),
            seed=None,
            hyperparameters=None,
            tune_new_entries=True,
            allow_new_entries=True,
            max_retries_per_trial=0,
            max_consecutive_failed_trials=3,
            overwrite=True,
            max_trials=n_trials,
        )
        tuner_instantiation_time = time.time() - tuner_instantiation_start_time
        print(f"Random Search tuner instantiated in {tuner_instantiation_time:.2f}s.")

        # Pass the instantiated tuner to the generic logic
        summary, tuner = self._run_generic_optimizer(model_name, tuner_random, "RandomSearch", max_epochs)
        if summary:
            summary['tuner_instantiation_seconds'] = tuner_instantiation_time
        return summary, tuner

    def gridOptimizer(self, model_name, n_trials, max_epochs=50):
        """Runs hyperparameter optimization using Grid Search."""
        build_fn = self.get_build_fn(model_name)

        tuner_instantiation_start_time = time.time()
        tuner_grid = kt.GridSearch(
            hypermodel=build_fn,
            objective=kt.Objective("val_accuracy", direction="max"),
            seed=None,
            hyperparameters=None,
            tune_new_entries=True,
            allow_new_entries=True,
            max_retries_per_trial=0,
            max_consecutive_failed_trials=3,
            overwrite=True,
            max_trials=n_trials,
        )
        tuner_instantiation_time = time.time() - tuner_instantiation_start_time
        print(f"Grid Search tuner instantiated in {tuner_instantiation_time:.2f}s.")

        # Pass the instantiated tuner to the generic logic
        summary, tuner = self._run_generic_optimizer(model_name, tuner_grid, "GridSearch", max_epochs)
        if summary:
            summary['tuner_instantiation_seconds'] = tuner_instantiation_time
        return summary, tuner
 
    def _build_cnn_model(self, hp): 

        xapp = self.datasets_register["xdata_app"][:]
        
        cnn_input_shape = (xapp.shape[1], 1) 
    
   
        model = Sequential()
        trial_seed_base = 8000   
        
     
        num_cnn_blocks = hp.Int('num_cnn_blocks', min_value=1, max_value=3)
        current_filters = hp.Choice('cnn_filters_start', values=[16, 32, 64, 128])
        filters_decay_rate = hp.Float('cnn_filters_decay', min_value=0.5, max_value=1.0)
        kernel_size = hp.Choice('cnn_kernel_size', values=[3, 5, 7])
        cnn_activation_fn = hp.Choice('cnn_activation', values=["relu", "elu"])
        use_batchnorm = hp.Boolean('cnn_use_batchnorm')
        use_pooling = hp.Boolean('cnn_use_pooling')
        pool_size = hp.Choice('cnn_pool_size', values=[2, 3])
        use_dropout_in_cnn = hp.Boolean('cnn_dropout_cnn_block')
        drop_ratio_val = hp.Float('Drop ratio', min_value=0.0, max_value=0.5)
        
        # Hyperparamètres pour la compilation
        learning_rate_val = hp.Float('Learning rate', min_value=1e-5, max_value=1e-1, sampling='log')
        optimizer_choice = hp.Choice('Optimizer', values=["Adam", "Rmsprop", "SGD"])

         
        
        # Paramètres fixes
        loss_function_val = "binary_crossentropy"
        final_activation_val = "sigmoid"  # Pour classification binaire
        
        # Construction des blocs CNN
        for i in range(num_cnn_blocks):
            layer_seed = trial_seed_base + i + 1
            
            # Premier bloc: inclut la couche d'entrée
            if i == 0:
                model.add(Conv1D(filters=int(current_filters), 
                            kernel_size=kernel_size,
                            activation=cnn_activation_fn,
                            padding='same',   
                            strides=1,   
                            input_shape= cnn_input_shape,   
                            kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=layer_seed)))
                # Batchnorm toujours après la première couche Conv comme dans votre code
                if use_batchnorm:
                    model.add(BatchNormalization())
            else:
                model.add(Conv1D(filters=int(current_filters), 
                            kernel_size=kernel_size,
                            activation=cnn_activation_fn,
                            padding='same',
                            strides=1,
                            kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=layer_seed)))
                if use_batchnorm:
                    model.add(BatchNormalization())
            
             
            if use_pooling:
                 
                pool_type = hp.Choice(f'pool_type_block_{i}', values=["max", "average"])
                if pool_type == "max":
                    model.add(MaxPool1D(pool_size=pool_size, strides=1, padding='same'))
                else:
                    model.add(AveragePooling1D(pool_size=pool_size, strides=1, padding='same'))
                
            # Ajout de Dropout dans les blocs CNN si activé
            if use_dropout_in_cnn and drop_ratio_val > 0:
                model.add(Dropout(drop_ratio_val, seed=layer_seed))
                
            # Appliquer la décroissance pour le nombre de filtres du prochain bloc
            current_filters = max(8, int(current_filters * filters_decay_rate))
        
        # Aplatir les caractéristiques pour les couches Dense qui suivent
        model.add(Flatten())
        

        num_mlp_layers = hp.Int('mlp_layers', min_value=1, max_value=3)
        current_mlp_units = hp.Int('mlp_units_start', min_value=32, max_value=256, step=32)
        mlp_units_decay_rate = hp.Float('mlp_units_decay', min_value=0.5, max_value=1.0)
        mlp_activation_fn = hp.Choice('mlp_activation', values=["relu", "tanh", "elu"])
        
        for i in range(num_mlp_layers):
            layer_seed = trial_seed_base + 100 + i
            
            model.add(Dense(units=int(current_mlp_units), 
                        activation=mlp_activation_fn,
                        kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=layer_seed)))
            
            
            if drop_ratio_val > 0:
                model.add(Dropout(drop_ratio_val, seed=layer_seed))
                
             
            current_mlp_units = max(8, int(current_mlp_units * mlp_units_decay_rate))
        
         
        model.add(Dense(1, activation=final_activation_val,
                    kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=trial_seed_base + 1000)))
        
        
        optimizer_instance = self.optimizer_func(optimizer_choice, learning_rate_val)
        
        # Compiler le modèle
        model.compile(optimizer=optimizer_instance, 
                    loss=loss_function_val,
                    metrics=['accuracy',
                            tf.keras.metrics.Precision(name='precision'),
                            tf.keras.metrics.Recall(name='recall')])
        
        print(model.optimizer)
        
        return model

    def _build_mlp_model(self, hp): 
        xapp = self.datasets_register["xdata_app"][:]
         
        """Builds and compiles an MLP model based on hp object."""
        model_id = "MLP"  
        print(f"--- Building MLP Model: {model_id} ---")
 

        model = Sequential(name=model_id)
 
        trial_seed = self.seed + hash(model_id) if hasattr(self, 'seed') else 42
        tf.random.set_seed(trial_seed)

       
        num_mlp_layers = hp.Int('mlp_layers', min_value=2, max_value=4)
        current_mlp_units = hp.Int('mlp_units_start', min_value=32, max_value=512, step=32)
        mlp_units_decay_rate = hp.Float('mlp_units_decay', min_value=0.25, max_value=1.0)
        mlp_activation_fn = hp.Choice('mlp_activation', values=["relu", "tanh", "elu"])
        drop_ratio_val = hp.Float('Drop ratio', min_value=0.0, max_value=0.5)

        learning_rate_val = hp.Float('Learning rate', min_value=1e-5, max_value=1e-1, sampling='log')
        optimizer_choice = hp.Choice('Optimizer', values=["Adam", "RMSprop", "SGD"])
        loss_function = "binary_crossentropy"
        final_activation = "sigmoid"  

        yapp = self.datasets_register["ydata_app"]
        if len(yapp.shape) == 1:
            out_ind = 1   
        else:
            out_ind = yapp.shape[1] 
         

        for i in range(num_mlp_layers):
            layer_seed = trial_seed + i + 1
            if i == 0 and hasattr(self, 'xapp'):  
                model.add(Dense(units=int(current_mlp_units), activation=mlp_activation_fn,
                                input_shape=(xapp.shape[1],),  
                                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=layer_seed)))
            elif i == 0:  
                print("Warning: First Dense layer added without explicit input_shape. Keras will infer it.")
                model.add(Dense(units=int(current_mlp_units), activation=mlp_activation_fn,
                                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=layer_seed)))
            else:
                model.add(Dense(units=int(current_mlp_units), activation=mlp_activation_fn,
                                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=layer_seed)))

            if drop_ratio_val > 0:
                model.add(Dropout(drop_ratio_val, seed=layer_seed))

            current_mlp_units = max(8, int(current_mlp_units * mlp_units_decay_rate))

        # Output layer
        model.add(Dense(out_ind, activation=final_activation,
                        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=trial_seed + 1000)))

        # Compile the model
         
        optimizer_instance = self.optimizer_func(optimizer_choice, learning_rate_val)

        if optimizer_instance is None:
  
            error_msg = (f"FATAL ERROR in _build_mlp_model: "
                         f"self.optimizer_func returned None for choice='{optimizer_choice}' and LR='{learning_rate_val}'. "
                         f"Please check the implementation of self.optimizer_func.")
            print(error_msg)


        model.compile(optimizer=optimizer_instance, loss=loss_function,
                    metrics=['accuracy',
                            tf.keras.metrics.Precision(name='precision'),
                            tf.keras.metrics.Recall(name='recall')])

        return model  
      
    def _build_lstm_model(self, hp): 
        
        """Builds and compiles an LSTM model based on hp object."""
        xapp = self.datasets_register["xdata_app"][:]
        
        model_id = "LSTM"
        print(f"--- Building LSTM Model: {model_id} ---")
        
        model = Sequential(name=model_id)
        
        trial_seed = self.seed + hash(model_id) if hasattr(self, 'seed') else 42
        tf.random.set_seed(trial_seed)


        if len(xapp.shape) == 2:
          input_shape = (xapp.shape[1], 1)
          print(f"Reshaped input_shape for LSTM: {input_shape}")
        else:
          input_shape = xapp.shape[1:]
          print(f"Using existing input_shape for LSTM: {input_shape}")
        
        # LSTM hyperparameters
        num_lstm_layers = hp.Int('lstm_layers', min_value=1, max_value=4)
        lstm_units_start = hp.Int('lstm_units_start', min_value=32, max_value=256, step=32)
        lstm_units_decay = hp.Float('lstm_units_decay', min_value=0.5, max_value=1.0)
        lstm_activation = hp.Choice('lstm_activation', values=["relu", "tanh", "sigmoid"])
        lstm_dropout = hp.Float('lstm_dropout', min_value=0.0, max_value=0.5)
        
        # MLP hyperparameters
        num_mlp_layers = hp.Int('mlp_layers', min_value=1, max_value=3)
        mlp_units_start = hp.Int('mlp_units_start', min_value=32, max_value=256, step=32)
        mlp_units_decay = hp.Float('mlp_units_decay', min_value=0.25, max_value=1.0)
        mlp_activation = hp.Choice('mlp_activation', values=["relu", "tanh", "elu"])
        
        # Training hyperparameters
        learning_rate_val = hp.Float('learning_rate', min_value=1e-5, max_value=1e-1, sampling='log')
        optimizer_choice = hp.Choice('optimizer', values=["Adam", "Rmsprop", "SGD"])
        
        current_lstm_units = lstm_units_start
        
        # Build LSTM layers
        for i in range(num_lstm_layers):
            layer_seed = trial_seed + i + 1
            
            return_sequences = (i < num_lstm_layers - 1)
            
            if i == 0:
                # First LSTM layer with input shape
                model.add(LSTM(
                    units=current_lstm_units,
                    input_shape=input_shape,
                    return_sequences=return_sequences,
                    activation=lstm_activation,
                    kernel_initializer=tf.keras.initializers.RandomUniform(
                        minval=-0.05, maxval=0.05, seed=layer_seed
                    ),
                    recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=layer_seed)
                ))
            else:
                # Subsequent LSTM layers
                model.add(LSTM(
                    units=current_lstm_units,
                    return_sequences=return_sequences,
                    activation=lstm_activation,
                    kernel_initializer=tf.keras.initializers.RandomUniform(
                        minval=-0.05, maxval=0.05, seed=layer_seed
                    ),
                    recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=layer_seed)
                ))
            
            # Add dropout if specified
            if lstm_dropout > 0:
                model.add(Dropout(lstm_dropout, seed=layer_seed))
            
            # Decay units for next layer
            current_lstm_units = max(16, int(current_lstm_units * lstm_units_decay))
        
        # Build MLP layers
        current_mlp_units = mlp_units_start
        for i in range(num_mlp_layers):
            layer_seed = trial_seed + 100 + i
            model.add(Dense(
                units=current_mlp_units,
                activation=mlp_activation,
                kernel_initializer=tf.keras.initializers.RandomUniform(
                    minval=-0.05, maxval=0.05, seed=layer_seed
                )
            ))
            current_mlp_units = max(8, int(current_mlp_units * mlp_units_decay))
        
        # Output layer
        model.add(Dense(
            1,
            activation="sigmoid",
            kernel_initializer=tf.keras.initializers.RandomUniform(
                minval=-0.05, maxval=0.05, seed=trial_seed + 1000
            )
        ))
        
        # Compile model
        optimizer_instance = self.optimizer_func(optimizer_choice, learning_rate_val)
        
        if optimizer_instance is None:
            error_msg = (f"FATAL ERROR in _build_lstm_model: "
                        f"self.optimizer_func returned None for choice='{optimizer_choice}' and LR='{learning_rate_val}'. "
                        f"Please check the implementation of self.optimizer_func.")
            print(error_msg)
        
        model.compile(
            optimizer=optimizer_instance,
            loss="binary_crossentropy",
            metrics=['accuracy',
                    tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall')]
        )
        
        return model

    def _build_rnn_model(self, hp):
        """Builds and compiles an RNN model based on hp object."""
        xapp = self.datasets_register["xdata_app"][:]
        
        model_id = "RNN"
        print(f"--- Building RNN Model: {model_id} ---")
        
        model = Sequential(name=model_id)
        
        trial_seed = self.seed + hash(model_id) if hasattr(self, 'seed') else 42
        tf.random.set_seed(trial_seed)
        
        # Check input shape and reshape if necessary
        print(f"Original xapp shape: {xapp.shape}")
        
 
        if len(xapp.shape) == 2:
 
            input_shape = (xapp.shape[1], 1)
            print(f"Reshaped input_shape for RNN: {input_shape}")
        else:
            # Input is already 3D
            input_shape = xapp.shape[1:]
            print(f"Using existing input_shape for RNN: {input_shape}")
        
        # RNN hyperparameters
        num_rnn_layers = hp.Int('rnn_layers', min_value=1, max_value=3)
        rnn_units_start = hp.Int('rnn_units_start', min_value=32, max_value=256, step=32)
        rnn_units_decay = hp.Float('rnn_units_decay', min_value=0.5, max_value=1.0)
        rnn_activation = hp.Choice('rnn_activation', values=["relu", "tanh", "sigmoid"])
        rnn_dropout = hp.Float('rnn_dropout', min_value=0.0, max_value=0.5)
        
        # MLP hyperparameters
        num_mlp_layers = hp.Int('mlp_layers', min_value=1, max_value=3)
        mlp_units_start = hp.Int('mlp_units_start', min_value=32, max_value=256, step=32)
        mlp_units_decay = hp.Float('mlp_units_decay', min_value=0.25, max_value=1.0)
        mlp_activation = hp.Choice('mlp_activation', values=["relu", "tanh", "elu"])
        
        # Training hyperparameters
        learning_rate_val = hp.Float('learning_rate', min_value=1e-5, max_value=1e-1, sampling='log')
        optimizer_choice = hp.Choice('optimizer', values=["Adam", "Rmsprop", "SGD"])
        
        current_rnn_units = rnn_units_start
        
        # Build RNN layers
        for i in range(num_rnn_layers):
            layer_seed = trial_seed + i + 1
            
            return_sequences = (i < num_rnn_layers - 1)
            
            if i == 0:
                # First RNN layer with input shape
                model.add(SimpleRNN(
                    units=current_rnn_units,
                    input_shape=input_shape,
                    return_sequences=return_sequences,
                    activation=rnn_activation,
                    kernel_initializer=tf.keras.initializers.RandomUniform(
                        minval=-0.05, maxval=0.05, seed=layer_seed
                    ),
                    recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=layer_seed)
                ))
            else:
                # Subsequent RNN layers
                model.add(SimpleRNN(
                    units=current_rnn_units,
                    return_sequences=return_sequences,
                    activation=rnn_activation,
                    kernel_initializer=tf.keras.initializers.RandomUniform(
                        minval=-0.05, maxval=0.05, seed=layer_seed
                    ),
                    recurrent_initializer=tf.keras.initializers.glorot_uniform(seed=layer_seed)
                ))
            
            # Add dropout if specified
            if rnn_dropout > 0:
                model.add(Dropout(rnn_dropout, seed=layer_seed))
            
            # Decay units for next layer
            current_rnn_units = max(16, int(current_rnn_units * rnn_units_decay))
        
        # Build MLP layers
        current_mlp_units = mlp_units_start
        for i in range(num_mlp_layers):
            layer_seed = trial_seed + 100 + i
            model.add(Dense(
                units=current_mlp_units,
                activation=mlp_activation,
                kernel_initializer=tf.keras.initializers.RandomUniform(
                    minval=-0.05, maxval=0.05, seed=layer_seed
                )
            ))
            current_mlp_units = max(8, int(current_mlp_units * mlp_units_decay))
        
        # Output layer
        model.add(Dense(
            1,
            activation="sigmoid",
            kernel_initializer=tf.keras.initializers.RandomUniform(
                minval=-0.05, maxval=0.05, seed=trial_seed + 1000
            )
        ))
        
        # Compile model
        optimizer_instance = self.optimizer_func(optimizer_choice, learning_rate_val)
        
        if optimizer_instance is None:
            error_msg = (f"FATAL ERROR in _build_rnn_model: "
                        f"self.optimizer_func returned None for choice='{optimizer_choice}' and LR='{learning_rate_val}'. "
                        f"Please check the implementation of self.optimizer_func.")
            print(error_msg)
        
        model.compile(
            optimizer=optimizer_instance,
            loss="binary_crossentropy",
            metrics=['accuracy',
                    tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall')]
        )
        
        return model

    def _build_autoencoder_model(self, hp):
        """Builds a joint autoencoder-classifier with multi-task learning."""
        xapp = self.datasets_register["xdata_app"][:]
        yapp = self.datasets_register["ydata_app"][:]
        
        model_id = "Autoencoder"
        print(f"--- Building Joint Autoencoder-Classifier Model: {model_id} ---")
        
        trial_seed = self.seed + hash(model_id) if hasattr(self, 'seed') else 42
        tf.random.set_seed(trial_seed)
        
        input_dim = xapp.shape[1]
        output_classes = len(np.unique(yapp))
        
        # Hyperparameters
        num_encoder_layers = hp.Int('encoder_layers', min_value=2, max_value=4)
        encoder_units_start = hp.Int('encoder_units_start', min_value=64, max_value=512, step=64)
        encoder_units_decay = hp.Float('encoder_units_decay', min_value=0.3, max_value=0.8)
        bottleneck_size = hp.Int('bottleneck_size', min_value=8, max_value=64, step=8)
        
        # Loss weighting for multi-task learning
        reconstruction_weight = hp.Float('reconstruction_weight', min_value=0.1, max_value=2.0)
        classification_weight = hp.Float('classification_weight', min_value=0.1, max_value=2.0)
        
        encoder_activation = hp.Choice('encoder_activation', values=["relu", "tanh", "elu"])
        dropout_rate = hp.Float('dropout_rate', min_value=0.0, max_value=0.5)
        learning_rate_val = hp.Float('learning_rate', min_value=1e-5, max_value=1e-1, sampling='log')
        optimizer_choice = hp.Choice('optimizer', values=["Adam", "RMSprop", "SGD"])
        
        # Build architecture
        encoder_layers = []
        current_units = encoder_units_start
        for i in range(num_encoder_layers):
            encoder_layers.append(current_units)
            current_units = max(bottleneck_size, int(current_units * encoder_units_decay))
        encoder_layers[-1] = bottleneck_size
        
        decoder_layers = encoder_layers[:-1][::-1] + [input_dim]
        
        # Build model
        inputs = tf.keras.Input(shape=(input_dim,), name='input')
        
        # Encoder
        x = inputs
        for i, units in enumerate(encoder_layers):
            layer_seed = trial_seed + i + 1
            x = Dense(units, activation=encoder_activation,
                    kernel_initializer=tf.keras.initializers.RandomUniform(
                        minval=-0.05, maxval=0.05, seed=layer_seed),
                    name=f'encoder_{i+1}')(x)
            if dropout_rate > 0:
                x = Dropout(dropout_rate, seed=layer_seed)(x)
        
        bottleneck = x
        
        # Decoder
        x = bottleneck
        for i, units in enumerate(decoder_layers):
            layer_seed = trial_seed + 100 + i
            activation = "sigmoid" if i == len(decoder_layers) - 1 else encoder_activation
            x = Dense(units, activation=activation,
                    kernel_initializer=tf.keras.initializers.RandomUniform(
                        minval=-0.05, maxval=0.05, seed=layer_seed),
                    name=f'decoder_{i+1}')(x)
            if dropout_rate > 0 and i < len(decoder_layers) - 1:
                x = Dropout(dropout_rate, seed=layer_seed)(x)
        
        reconstruction_output = x
        
        # Classifier head
        if output_classes == 2:
            classification_output = Dense(1, activation="sigmoid", name='classification')(bottleneck)
        else:
            classification_output = Dense(output_classes, activation="softmax", name='classification')(bottleneck)
        
        # Create joint model with multiple outputs
        model = tf.keras.Model(
            inputs=inputs,
            outputs=[reconstruction_output, classification_output],
            name='joint_autoencoder_classifier'
        )
        
        # Compile with multiple losses
        optimizer_instance = self.optimizer_func(optimizer_choice, learning_rate_val)
        
        model.compile(
            optimizer=optimizer_instance,
            loss={
                'decoder_' + str(len(decoder_layers)): 'mse',  
                'classification': 'binary_crossentropy' if output_classes == 2 else 'sparse_categorical_crossentropy'
            },
            loss_weights={
                'decoder_' + str(len(decoder_layers)): reconstruction_weight,
                'classification': classification_weight
            },
            metrics={
                'classification': ['accuracy', 
                                tf.keras.metrics.Precision(name='precision'),
                                tf.keras.metrics.Recall(name='recall')]
            }
        )
        
        return model

    def _build_wide_and_deep_model(self, hp):
        xapp = self.datasets_register["xdata_app"][:]
        input_dim = xapp.shape[1]
        input_shape = (input_dim,)

        # --- Définition des Hyperparamètres ---

        # Hyperparamètres pour les couches "Deep"
        num_deep_layers = hp.Int('num_deep_layers', min_value=1, max_value=5)
        deep_units_start = hp.Int('deep_units_start', min_value=32, max_value=512, step=32)
        deep_units_decay = hp.Float('deep_units_decay', min_value=0.5, max_value=1.0)
        deep_activation = hp.Choice('deep_activation', values=['relu', 'tanh', 'elu'])
        dropout_rate = hp.Float('dropout_rate', min_value=0.0, max_value=0.5, step=0.05)

        # Hyperparamètres pour la compilation
        learning_rate = hp.Float('learning_rate', min_value=1e-5, max_value=1e-1, sampling='log')
        optimizer_choice = hp.Choice('optimizer', values=["Adam", "RMSprop", "SGD"])

        # Couche d'entrée
        input_layer = Input(shape=input_shape, name='input_layer')

        wide_part = Dense(1, activation=None, name='wide_part')(input_layer)

        # Partie "Deep" : une série de couches denses
        deep_part = input_layer
        current_deep_units = deep_units_start
        
        for i in range(num_deep_layers):
            deep_part = Dense(
                units=int(current_deep_units),
                activation=deep_activation,
                name=f'deep_dense_{i}'
            )(deep_part)
            
            # Ajout de Dropout après chaque couche "deep"
            if dropout_rate > 0:
                deep_part = Dropout(dropout_rate, name=f'deep_dropout_{i}')(deep_part)
                
            # Décroissance du nombre de neurones pour la couche suivante
            current_deep_units = max(8, int(current_deep_units * deep_units_decay))

        # Combinaison des deux parties
        combined = Concatenate(name='concatenate')([wide_part, deep_part])

        # Couche de sortie finale
        output_layer = Dense(1, activation='sigmoid', name='output_layer')(combined)

        # Création du modèle final
        model = Model(inputs=input_layer, outputs=output_layer)
 
        optimizer_instance = self.optimizer_func(optimizer_choice, learning_rate)

        model.compile(
            optimizer=optimizer_instance,
            loss=BinaryCrossentropy(),  # ou "binary_crossentropy"
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        
        return model

    #==================================================================
    #==================================================================


    def estimate_single_trial_time(self, model_name, xapp, yapp, epochs):
        print("\n--- Lancement d'un essai pour l'estimation du temps ---")
        hp = kt.HyperParameters()
        hp.Fixed('Optimizer', "Adam")
        hp.Fixed('Learning rate', 1e-3)
        hp.Fixed('Drop ratio', 0)


        if model_name == "MLP": 
            hp.Fixed('mlp_layers', 4); hp.Fixed('mlp_units_start', 512)
            hp.Fixed('mlp_units_decay', 1); hp.Fixed('mlp_activation', "relu")

            model = self._build_mlp_model(hp)
            
        elif model_name == "CNN":
            hp.Fixed('num_cnn_blocks', 2); hp.Fixed('cnn_filters_start', 64)
            hp.Fixed('cnn_filters_decay', 0.8); hp.Fixed('cnn_kernel_size', 3)
            hp.Fixed('cnn_activation', "relu"); hp.Fixed('cnn_use_batchnorm', True)
            hp.Fixed('cnn_use_pooling', True); hp.Fixed('cnn_pool_size', 2)
            hp.Fixed('cnn_dropout_cnn_block', True);  

            model = self._build_cnn_model(hp)
             
        elif model_name == "LSTM":
            hp.Fixed('lstm_layers', 2); hp.Fixed('lstm_units_start', 64)
            hp.Fixed('lstm_units_decay', 0.8); hp.Fixed('lstm_activation', "relu")
            hp.Fixed('lstm_dropout', 0.25); hp.Fixed('mlp_layers', 2)
            hp.Fixed('mlp_units_start', 128); hp.Fixed('mlp_units_decay', 0.6)
            hp.Fixed('mlp_activation', "relu"); 

            model = self._build_lstm_model(hp)

        elif model_name == "RNN":
            hp.Fixed('rnn_layers', 2); hp.Fixed('rnn_units_start', 64)
            hp.Fixed('rnn_units_decay', 0.8); hp.Fixed('rnn_activation', "relu")
            hp.Fixed('rnn_dropout', 0.25); hp.Fixed('mlp_layers', 2)
            hp.Fixed('mlp_units_start', 128); hp.Fixed('mlp_units_decay', 0.6)
            hp.Fixed('mlp_activation', "relu"); 
        
            model = self._build_rnn_model(hp)

        elif model_name == "Autoencoder":
            hp.Fixed('encoder_layers', 2); hp.Fixed('encoder_units_start', 128)
            hp.Fixed('encoder_units_decay', 0.6); hp.Fixed('bottleneck_size', 32)
            hp.Fixed('reconstruction_weight', 1.0); hp.Fixed('classification_weight', 1.0)
            hp.Fixed('encoder_activation', "relu");  

            model = self._build_autoencoder_model(hp)
 
            model.fit(xapp, [xapp, yapp], epochs=epochs, verbose=0, batch_size=32)
            duration = time.time() - start_time
            print(f"--- Essai de benchmark terminé en {duration:.2f} secondes ---")
            return duration
        
        elif model_name == "Wide and Deep":
            hp.Fixed('num_deep_layers', 3); hp.Fixed('deep_units_start', 128)
            hp.Fixed('deep_units_decay', 0.8); hp.Fixed('deep_activation', "relu")
            hp.Fixed('dropout_rate', 0.25); 

            model = self._build_wide_and_deep_model(hp)


        elif model_name == "AutoInt":
            train_df, _, _, cat_cols, cont_cols = self._prepare_data(xapp, yapp)
            
            # --- Config des données et du modèle
            data_config = DataConfig(
                target=["target"],
                continuous_cols=cont_cols,
                categorical_cols=cat_cols,
            )
            optimizer_config = OptimizerConfig(optimizer="Adam")
            trainer_config = TrainerConfig(
                batch_size=min(256, len(train_df)),
                max_epochs=2,
                early_stopping=None,
                progress_bar=None
            )
            model_config = self._get_autoint_config({
                "Layers": "[64, 32]",
                "Attention Dim": 32,
                "Attention Heads": 4,
                "Dropout": 0.1,
                "Learning rate": 1e-3,
                "Seed": 42
            })
            
            # --- Instancie et entraîne
            tabular_model = TabularModel(
                data_config=data_config,
                model_config=model_config,
                optimizer_config=optimizer_config,
                trainer_config=trainer_config
            )
            start_time = time.time()
            tabular_model.fit(train=train_df)
            duration = time.time() - start_time
            print(f"AutoInt benchmark: {duration:.2f}s")
            return duration
            

        start_time = time.time()
        model.fit(xapp, yapp, epochs=2, verbose=0, batch_size=32)
        duration = time.time() - start_time
        print(f"--- Essai de benchmark terminé en {duration:.2f} secondes ---")
        return duration



   
   

    seed = 8000
    
  



"""     
ins=DeepLearningBackend(1, 1)
ins.run_dl()
a=ins.returnvalue()
"""
