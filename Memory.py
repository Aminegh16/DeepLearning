import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
import numpy as np
import seaborn as sns
from tensorflow.keras.utils import to_categorical

class Memory:
    def __init__(self,num_classes=None) :

        # self.data = pd.DataFrame()
        self.dataraw = pd.DataFrame()
        self.dataraw_origin = pd.DataFrame() 
        self.dataraw_fmanagement = pd.DataFrame() 
        self.label = ""
        self.run_frame = None
        self.num_classes=0
        self.path = ""

    #=====================================================#
        data = load_breast_cancer()
  
        X =  data.data 
        y =  data.target 

    #=====================================================#

        # data = load_iris()
        # df = pd.DataFrame(data.data, columns=data.feature_names)
        # df['target'] = data.target   

        
        # X = df.drop('target', axis=1).values  
        # y = to_categorical(df['target'].values)   

    #======================================================#



        
        xapp, xtest, yapp, ytest = train_test_split(X, y, test_size=0.2, random_state=42)
        xapp, xval, yapp, yval = train_test_split(xapp, yapp, test_size=0.25, random_state=42)

        self.data = {
        "xdata_app": xapp,
        "ydata_app": yapp,
        "xdata_val": xval,
        "ydata_val": yval,
        "xdata_test": xtest,
        "ydata_test": ytest

        }


        

 


        self.cnn_params = {
        "model_1": {  
            "CNN": {
                0: {'Convolutional layer': {'Number of Filters/Kernels': [16], 'Filters/Kernels size': [3], 'Activation function': ['relu'], 'Strides': [1], 'Padding': ['same']}}, 
                1: {'Pooling layer': {'Type of Pooling Layer': 'Max Pooling', 'Pool Size': [2], 'Strides': [2]}}, 
                2: {'Drop out layer': {'Drop Ratio': [0.1]}}, 
                3: {'Convolutional layer': {'Number of Filters/Kernels': [32], 'Filters/Kernels size': [3], 'Activation function': ['relu'], 'Strides': [1], 'Padding': ['same']}}, 
                4: {'Pooling layer': {'Type of Pooling Layer': 'Max Pooling', 'Pool Size': [2], 'Strides': [2]}}, 
                5: {'Drop out layer': {'Drop Ratio': [0.1]}}
            },
            "MLP": {
                "layers_config": {
                    1: {"Number of Nodes": [128], "Activation Function": ["relu"]},
                    2: {"Number of Nodes": [64], "Activation Function": ["relu"]},
                    3: {'Number of Nodes': [32], 'Activation Function': ['Relu']},
 
                },
                "hp_config": {
                    "Optimizer": ["Adam"],
                    "Learning rate": [0.001],
                    "Loss function": ["binary_crossentropy"],
                    "Number of epochs": [50],
                    "Activate Early Stopping": True
                }
            }
        }
        }

        self.rnn_params = {
            'model': {
                'RNN': {
                    0: {'Simple RNN layer': {'Units of Next': [16],'Retur Sequence':['True'],'Return state':['True'],'Activation Function':['Linear']}},
                    1: {'Drop out layer': {'Drop Ratio':[0.1]}},
                    2: {'Simple RNN layer': {'Units of Next': [16],'Retur Sequence':['True'],'Return state':['True'],'Activation Function':['Linear']}},
                    3: {'Drop out layer': {'Drop Ratio': [0.1]}},
                    4: {'Simple RNN layer': {'Units of Next': [16],'Retur Sequence':['True'],'Return state':['True'],'Activation Function':['Linear']}},
                    5: {'Drop out layer': {'Drop Ratio': [0.1]}},
                },
                'MLP': {
                    'layers_config': {
                        0: {'Number of Nodes': 128, 'Activation Function': ['Relu']},
                        1: {'Number of Nodes': 64, 'Activation Function': ['Relu']},
                        2: {'Number of Nodes': 32, 'Activation Function': ['Relu']},

                    },
                    'hp_config': {
                        'Learning rate': [0.001],
                        'Number of epochs': [50],
                        'Drop ratio':[0.2],
                        'Optimizer': ['Adam'],
                        'Loss function':[ 'Mean Squared Error (MSE)'],
                        'Activate Early Stopping': [True]
                    }
                }
            }}

        self.lstm_params = {
            'model_lstm':{
                'LSTM':  {
                    0: {'Simple LSTM layer': {'Units of Next': [16],'Retur Sequence':['True'],'Return state':['True'],'Activation Function':['Linear']}},
                    1: {'Drop out layer': {'Drop Ratio': [0.1]}},
                    2: {'Simple LSTM layer': {'Units of Next': [16],'Retur Sequence':['True'],'Return state':['True'],'Activation Function':['Linear']}},
                    3: {'Drop out layer': {'Drop Ratio': [0.1]}},
                    4: {'Simple LSTM layer': {'Units of Next': [16],'Retur Sequence':['True'],'Return state':['True'],'Activation Function':['Linear']}},
                    5: {'Drop out layer': {'Drop Ratio': [0.1]}},
                },
                'MLP': {
                    'layers_config': {
                        0: {'Number of Nodes': 64, 'Activation Function': ['Relu']},
                        1: {'Number of Nodes': 32, 'Activation Function': ['Relu']},
                        2: {'Number of Nodes': 16, 'Activation Function': ['Relu']},
                        3: {'Number of Nodes': 8, 'Activation Function': ['Relu']},
                        4: {'Number of Nodes': 4, 'Activation Function': ['Relu']},
                        5: {'Number of Nodes': 2, 'Activation Function': ['Linear']}
                    },
                    'hp_config': {
                        'Learning rate': 0.01,
                        'Number of epochs': 10,
                        'Drop ratio':0,
                        'Optimizer': 'Adam',
                        'Loss function': 'Mean Squared Error (MSE)',
                        'Activate Early Stopping': False
                    }
                }
            }}

        self.autoencoder_params = {
        'model_1': {
            'layers_config': {
                    0: {'Number of Nodes': [128], 'Activation Function': ['relu']},
                    1: {'Number of Nodes': [64], 'Activation Function': ['relu']},
                    2: {'Number of Nodes': [32], 'Activation Function': ['relu']}
            },
            'hp_config': {
                'Learning rate': [0.001],
                'Number of epochs': [50],
                'Drop ratio': [0.3],
                'Optimizer': ['Adam'],
                'Loss function': ['binary_crossentropy'],
                'Activate Early Stopping': [True],
                'Batch Size': [64]
                }   
        }
        }

        self.mlp_params = {
        "model_1": { 
            "hp_config": {  
                "Optimizer": ["Adam"],
                "Learning rate": [0.001],
                "Loss function": ["binary_crossentropy"],
                'Drop ratio':[0.2],
                "Number of epochs": [50],
                "Activate Early Stopping": True
            },
            "layers_config": {  
                0: {'Number of Nodes': 128, 'Activation Function': ['Relu']},
                1: {'Number of Nodes': 64, 'Activation Function': ['Relu']},
                2: {'Number of Nodes': 32, 'Activation Function': ['Relu']},
            }}
        }

 
        self.tabnet_params = {
            "model_TabNet_1": {
                    "hp_config": {
                        "Learning rate": 0.001,      
                        "Optimizer": "Adam",
                         
                        "Batch Size": 64,       
                        "Number of epochs": 20,
                        "Activate Early Stopping": True,
                        "Number of epochs": 100,          
                        "Patience": 15,          
                        "optimize_model": False, 
                        "Number of Trials": 10, 
                        "Strategy": "random_search",   
                }
            } 
            }
        
        self.tabtransformer_params = {
            "model_TabTransformer_1": {
            "hp_config": {
                "Learning rate": 0.001,
                 
                "Transformer Activation": "GEGLU",
                "Optimizer": "Adam",     
 
                "Batch Size": 64,        
                "Number of epochs": 20,
                "Activate Early Stopping": True,

                "optimize_model": True, 
                "Number of Trials": 10, 
                "Strategy": "random_search",  
                } 
            
        
        } }
       
        self.wideanddeep_params = {
           "model": {
             "hp_config": {
                "deep_layers": [256, 128, 64],
                "Dropout": 0.2,
                "Learning rate": 0.0005,
                "Number of epochs": 20,
                "Activate Early Stopping": True,
                "patience": 5

        } }}


        self.FTTransformer_params = {
            "model_FTTransformer": {
                "hp_config": {
            "Optimizer": "Adam",
            "Learning rate": 0.005,
             
            "Batch Size": 64,         
            "Number of epochs": 20,
            "Activate Early Stopping": True,
            "epochs": 100,           
            "Patience": 15,

            "optimize_model":False,
            "Number of Trials": 10, 
            "Strategy": "random_search",   
               } 
               }
        }
   
        self.nodeclassifier_params = {
            "model_Node Classifier": {
                "hp_config": {
                    "Learning rate": 0.01,
                    "Number of epochs": 10,
                    "Drop ratio":0,
                    "Optimizer": "Adam",
                    
                    "Activate Early Stopping":True,
                    "Batch Size": 32,
                    "Number of Layers": 2,
                    "Number of Trees": 20,

                    "optimize_model": False, 
                    "Number of Trials": 10, 
                    "Strategy": "random_search",
                     

                }
            },
            "model Node Classifier_2": {
                "hp_config": {
                    "Learning rate": 0.005,
                    "Number of epochs": 15,
                    "Drop ratio":0.1,
                    "Optimizer": "Adam",
                     
                    "Activate Early Stopping":True,
                    "Batch size": 256,
                    "Number of Layers": 4,
                    "Number of Trees": 15,

                    "optimize_model": False, 
                    "Number of Trials": 10, 
                    "Strategy": "random_search",
                     

                }
            }
        }

        
        self.gate_params = {
            "Model1": {
          "hp_config": {
            "Optimizer": "Adam",
            "Learning rate": 0.0001,
            "Number of epochs": 10,
            "Batch Size": 32,
            "Activate Early Stopping": True,
            
            "Number of Layers": 2,        
            "Number of Trees": 5,       
 
            "optimize_model":False, 
            "Number of Trials": 10, 
            "Strategy": "random_search", 

        },
        "layers_config": {
            "1": {"Number of Nodes": 32, "Activation Function": "relu"},
            "2": {"Number of Nodes": 16, "Activation Function": "relu"},
        }
        }

         }
 
        self.autoint_params = {

           'model AutoInt_Default': {
              'hp_config': {
                    "Layers": "[64, 32]",       
                    "Dropout": 0.1,                  
                    "Activation Function": "ReLU",            
                    "Optimizer": "Adam",           
                    "Batch Size": 256,              
                    "Number of epochs": 50, 
                    "Activate Early Stopping": True,
                     
                       
                    "Learning rate": 0.001, 
    
                    "optimize_model": False,
                    "Number of Trials": 10, 
                    "Strategy": "random_search", 
      
        }
         }

        }

        self.danet_params = {
            "Model1": {
                "hp_config": {
                    "Optimizer": "Adam",
                    "Learning rate": 0.001,
                    "Number of epochs": 10,
                    "Batch Size": 32,
                    "Number of Layers": 8,
 
                     
                     
                    "Dropout": 0.0,
                    "Seed": 42,

                    "optimize_model":False,
                    "Number of Trials": 10, 
                    "Strategy": "random_search", 

                }
            }
        }

        self.categoryembedding_params = {
            "Model1": {
                "hp_config": {
                    "Optimizer": "Adam",
                    "Layers": 128-64-32,  
                    "Activation Function": "ReLU",    
                    "Dropout": 0.0,    
                    "Learning rate": 1e-3,
                    "Dropout": 0.0,
                    "Activate Early Stopping": True,
                    "Batch Size": 32,
                    "Number of epochs": 20,
                     

                    "optimize_model":False,
                    "Number of Trials": 10, 
                    "Strategy": "random_search", 

                }
            }
        }

        self.mdn_params = {
            "Model1": {
                "hp_config": {
                    "Optimizer": "Adam",
                    "Learning rate": 1e-3,
                    "Embedding Dropout": 0.0,
                    "Number of epochs": 20,
                    "Batch Size": 32,
                    
                }
            }
        }

        self.resnet_params = {
        "model_resnet_1": {
            "hp_config": {
                "Optimizer": "Adam",
                "Learning rate": 0.001,
                "Drop ratio": 0.2,
                "Number of epochs": 50,
                "Activate Early Stopping": True
            },
            "layers_config": [
                {"Layer": 1, "Number of Nodes": 64},
                {"Layer": 2, "Number of Nodes": 32}
            ]
        }
    }



        self.gandalf_params = {
            "Model1": {
                "hp_config": {
                    "Optimizer": "Adam",
                    "Number of Layers": 8,
                    "Activation Function": "ReLU",
                      

                    "Learning rate": 0.02,
                    "Number of epochs": 20,
                    "Batch Size": 32,
                    
                     
  
                    "Dropout": 0.0,
                    "Seed": 42,
                    "optimize_model": False,
                    "Number of Trials": 10, 
                    "Strategy": "random_search",                     

                }
            }
        }

        self.model_search_spaces = {

               "FTTransformer": {
                "model_config__input_embed_dim": [16, 32, 64],
                "model_config__num_attn_blocks": [2, 3, 4],   
                "model_config__ff_hidden_multiplier": [2, 4],
                "model_config__transformer_activation": ["GEGLU", "ReLU"],   
                "model_config__embedding_dropout": [0.0, 0.1, 0.2],
                "optimizer_config__optimizer": ["AdamW", "Adam"], 
            },
            "AutoInt": {
                "model_config__attn_embed_dim": [16, 32],
                "model_config__num_heads": [2, 4],
                "model_config__dropout": [0.0, 0.1],
                "optimizer_config__optimizer": ["Adam", "SGD"],
                
            },
            "GATE": {
                "model_config__gflu_stages": [2,4,6],
                "model_config__num_trees": [20,24,30],
                "model_config__tree_depth": [5,7,9],
                "model_config__tree_dropout":[0.0, 0.1, 0.2],
                "optimizer_config__optimizer": ["AdamW", "Adam"],
            },
            "DANet": {
                "model_config__embedding_dropout": [0.0, 0.1, 0.2],
                "model_config__n_layers": [4, 8, 10],
                "model_config__abstlay_dim_1": [32, 64, 128],
                "model_config__abstlay_dim_2": [32, 64, 128],
                "model_config_k": [2, 4, 6],
                "model_config__embedding_dropout": [0.0, 0.1, 0.2],
                "optimizer_config__optimizer": ["AdamW", "Adam"],
            },
            "CategoryEmbedding" :{
                "model_config__layers": ["1024-512-512", "1024-512-256", "1024-512-128"],
                "model_config.head_config__dropout": [0.1, 0.2, 0.3],
                "model_config__activation": ["ReLU", "LeakyReLU"],
                "model_config__embedding_dropout": [0.0, 0.1, 0.2],
                "optimizer_config__optimizer": ["AdamW", "Adam"],
                "model_config__initialization": ["kaiming", "xavier", "random"],


            },
            "GANDALF": {
                "model_config__gflu_stages" : [2,4],
                "model_config__gflu_dropout": [0.0, 0.1],
                "model_config__gflu_feature_init_sparsity": [0.1, 0.2, 0.3],

            },
            "NODE": {
                "model_config__num_trees": [20, 24 ,30],
                "model_config__num_layers": [2, 4, 6],
                "model_config__depth": [5, 7, 9],
                "model_config__choice_function": ["entmax15", "sparsemax"],
            },
            "TabNet": {
                "model_config__n_d": [4, 6, 8],
                "model_config__n_a": [4, 6, 8],
                "model_config__n_steps": [3, 5, 7],

            },
            "TabTransformer":{
                "model_config__embedding_dim": [16, 32, 64],
                "model_config__num_heads": [2, 4, 8],
                "model_config__num_transformer_blocks": [1, 2, 3],
                "model_config__ff_dim": [32, 64, 128],
                "model_config__dropout_rate": [0.1, 0.2, 0.3],
            },


        }



        self.hyperparameter_options = {
            "Units of Next": [16, 32, 64, 128, 256],
            "Drop Ratio": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "Optimizer": ["Adam", "SGD", "RMSprop", "Adagrad"],
            "Learning rate": [0.1, 0.01, 0.005, 0.001, 0.0005, 0.0001],
            "Loss Function": [ "MSELoss ", "CrossEntropyLoss"],
            "Drop ratio": [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5],
            "Number of epochs": [10, 25, 50, 100, 200, 500, 1000],
            "Activate Early Stopping": [True, False],
            "Activation Function": ["relu", "sigmoid", "tanh", "softmax", "leaky_relu"],
            "Number of Nodes": [1, 3, 16, 32, 64, 128, 256, 512],
            "Units": [25, 50, 100, 200],
            "Filters": [16, 32, 64, 128, 256],
            "Kernel Size": [3, 5, 7],
            "Pool Size": [2, 3, 4],
            "Batch Size": [16, 32, 64, 128, 256],
            "Number Of Filters/Kernels": [16, 32, 64, 128, 256],
            "Filters/Kernels size": [3, 5, 7],
            "Strides": [1, 2, 3],
            "Padding": ["valid", "same"],
            "Type of Pooling Layer": ["Max Pooling", "Average Pooling"],
            "Number of Layers": [1, 2, 3, 4, 5],
            "Dropout": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "Layers": ["64-32", "128-64", "256-128"],  
            "Transformer Activation": ["GEGLU", "ReLU", "GELU"],   
            "deep_layers": [64, 128, 256],
            "Strategy": ["random_search", "grid_search"],
        }


    def update_deep_learning_models_choices(self, new_choices):
        self.deep_learning_models_choices = new_choices

    def update_deep_learning_setting_choice(self, new_choices):
        self.deep_learning_setting_choice = new_choices

    def get_model_params(self, model_name):
        """Récupère les paramètres d'un modèle spécifique"""
        model_attr_map = {
            "MLP": "mlp_params",
            "CNN": "cnn_params", 
            "RNN": "rnn_params",
            "LSTM": "lstm_params",
            "Autoencoder": "autoencoder_params",
            "TabNet": "tabnet_params",
            "TabTransformer": "tabtransformer_params",
            "FTTransformer": "FTTransformer_params",
            "TabPFN": "tabpfn_params",
            "Wide and Deep": "wideanddeep_params",
            "Node Classifier": "nodeclassifier_params",
            "DANet": "danet_params",
            "AutoInt": "autoint_params",
            "GATE": "gate_params",
            "Category Embedding": "categoryembedding_params",
            "GANDALF": "gandalf_params",
            "Wide and Deep": "wideanddeep_params",
            "MDN": "mdn_params",
            "resnet": "resnet_params",
        }
        
        attr_name = model_attr_map.get(model_name)
        if attr_name and hasattr(self, attr_name):
            return getattr(self, attr_name)
        return None

    def update_model_params(self, model_name, new_params):
        """Met à jour les paramètres d'un modèle"""
        model_attr_map = {
            "MLP": "mlp_params",
            "CNN": "cnn_params",
            "RNN": "rnn_params", 
            "LSTM": "lstm_params",
            "Autoencoder": "autoencoder_params",
            "TabNet": "tabnet_params",
            "TabTransformer": "tabtransformer_params",
            "FTTransformer": "FTTransformer_params",
            "TabPFN": "tabpfn_params",
            "Wide and Deep": "wideanddeep_params",
            "Node Classifier": "nodeclassifier_params",
            "DANet": "danet_params",
            "AutoInt": "autoint_params",
            "GATE": "gate_params",
            "Category Embedding": "categoryembedding_params",
            "GANDALF": "gandalf_params",
            "resnet": "resnet_params",

            
        }
        
        attr_name = model_attr_map.get(model_name)
        if attr_name and hasattr(self, attr_name):
            setattr(self, attr_name, new_params)
            return True
        return False

    
    
 
