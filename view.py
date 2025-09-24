import customtkinter
import tkinter
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import traceback # For detailed error printing
from DeepLearningModel import DeepLearningBackend
from Memory import Memory
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf, SCMode
from omegaconf.base import ContainerMetadata
import copy
from typing import Any
import keras_tuner as kt
from pprint import pprint
import threading
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import plotly.express as px
import plotly.io as pio

class ResultsDisplayWindow(customtkinter.CTkToplevel):
    def __init__(self, parent, results_df: pd.DataFrame):
        super().__init__(parent)
        self.title("Tableau de Bord d'Analyse des Résultats") # Titre plus évocateur
        self.geometry("1800x950")
        self.grab_set()

        if results_df is None or results_df.empty:
            label = customtkinter.CTkLabel(self, text="Aucun résultat à afficher.")
            label.pack(pady=50, padx=50)
            return

        self.original_df = results_df.copy()
        
        # --- Prétraitement initial ---
        self.preprocess_data()

        # --- Cadre principal ---
        main_frame = customtkinter.CTkFrame(self)
        main_frame.pack(pady=10, padx=10, fill="both", expand=True)

        # --- Barre de navigation supérieure ---
        nav_frame = customtkinter.CTkFrame(main_frame)
        nav_frame.pack(pady=(0, 10), fill="x")

        self.table_button = customtkinter.CTkButton(nav_frame, text="Vue Tableau Détaillé", command=self.show_table_view)
        self.table_button.pack(side="left", padx=5)

        ### MODIFIÉ ###: Le bouton mène maintenant à un tableau de bord complet
        self.dashboard_button = customtkinter.CTkButton(nav_frame, text="Tableau de Bord d'Analyse", command=self.show_dashboard_view)
        self.dashboard_button.pack(side="left", padx=5)
        
        # --- Vue Tableau (légèrement modifiée) ---
        self.table_view_frame = customtkinter.CTkFrame(main_frame, fg_color="transparent")
        self.setup_table_view_components(self.table_view_frame)

        # --- Vue Tableau de Bord (complètement nouvelle) ---
        self.dashboard_view_frame = customtkinter.CTkFrame(main_frame, fg_color="transparent")
        self.setup_dashboard_view_components(self.dashboard_view_frame)

        # Affichage initial
        self.show_table_view()

    def preprocess_data(self):
        """Nettoie et prépare les données une seule fois."""
        if 'Model' not in self.original_df.columns:
            if 'Model ID' in self.original_df.columns:
                self.original_df['Model'] = self.original_df['Model ID'].apply(lambda x: x.split(':')[1].strip() if isinstance(x, str) and ':' in x else x)
            else:
                self.original_df['Model'] = "Unknown"
        
        if 'Profile' not in self.original_df.columns:
            if 'CLF Configuration' in self.original_df.columns:
                self.original_df['Profile'] = self.original_df['CLF Configuration']
            else:
                self.original_df['Profile'] = "default"
        
        # S'assurer que les métriques sont numériques et dans un range [0, 100]
        for col in self.original_df.columns:
            if any(metric in col for metric in ['accuracy', 'fscore', 'precision', 'recall']):
                self.original_df[col] = pd.to_numeric(self.original_df[col], errors='coerce').clip(0, 100)

        # Garder une copie du DF avec les meilleures performances par modèle pour les graphiques
        self.best_models_df = self.original_df.loc[self.original_df.groupby('Model')['accuracy-test'].idxmax()].copy()


    # --- Gestion de l'affichage des vues principales ---
    def show_table_view(self):
        """Affiche la vue Tableau et cache le tableau de bord."""
        self.dashboard_view_frame.pack_forget()
        self.table_view_frame.pack(fill="both", expand=True)
        self.table_button.configure(state="disabled")
        self.dashboard_button.configure(state="normal")
        self.apply_filters_and_sort() # Rafraîchir les données du tableau

    def show_dashboard_view(self):
        """Affiche le Tableau de Bord et cache la vue tableau."""
        self.table_view_frame.pack_forget()
        self.dashboard_view_frame.pack(fill="both", expand=True)
        self.table_button.configure(state="normal")
        self.dashboard_button.configure(state="disabled")
        # Afficher le premier type d'analyse par défaut
        self.on_dashboard_type_change()

    # ===================================================================
    # SECTION 1: VUE TABLEAU DÉTAILLÉ (Votre code, mais amélioré)
    # ===================================================================
    def setup_table_view_components(self, parent_frame):
        """Crée tous les widgets pour la vue tableau."""
        self.controls_frame = customtkinter.CTkFrame(parent_frame)
        self.controls_frame.pack(pady=(0, 10), padx=0, fill="x")
        self.tree_frame = customtkinter.CTkFrame(parent_frame)
        self.tree_frame.pack(pady=0, padx=0, fill="both", expand=True)
        self.status_frame = customtkinter.CTkFrame(parent_frame)
        self.status_frame.pack(pady=(5,0), padx=0, fill="x")
        self.buttons_frame = customtkinter.CTkFrame(parent_frame)
        self.buttons_frame.pack(pady=(10, 0), padx=0, fill="x")

        self.setup_ui_controls(self.controls_frame)
        self.setup_treeview(self.tree_frame)
        self.setup_status_bar(self.status_frame)
        self.setup_action_buttons(self.buttons_frame)
    
    # setup_ui_controls, setup_treeview, etc. sont vos méthodes, avec les améliorations
    # de groupement et de surlignage que nous avions discutées.
    # Je les garde ici pour que le code soit complet.
    def setup_ui_controls(self, parent_frame):
        parent_frame.grid_columnconfigure(1, weight=1)
        filter_frame = customtkinter.CTkFrame(parent_frame)
        filter_frame.grid(row=0, column=0, padx=10, pady=5, sticky="nsw")
        filter_label = customtkinter.CTkLabel(filter_frame, text="Afficher les Colonnes", font=customtkinter.CTkFont(weight="bold"))
        filter_label.pack(anchor="w", padx=5)
        self.filter_vars = {}
        all_columns = sorted(list(self.original_df.columns))
        checkbox_canvas = tkinter.Canvas(filter_frame, height=80, bg="#2b2b2b", highlightthickness=0)
        checkbox_scrollbar = customtkinter.CTkScrollbar(filter_frame, command=checkbox_canvas.yview, orientation="vertical")
        scrollable_frame = customtkinter.CTkFrame(checkbox_canvas)
        scrollable_frame.bind("<Configure>", lambda e: checkbox_canvas.configure(scrollregion=checkbox_canvas.bbox("all")))
        checkbox_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        checkbox_canvas.configure(yscrollcommand=checkbox_scrollbar.set)
        checkbox_canvas.pack(side="left", fill="both", expand=True)
        checkbox_scrollbar.pack(side="right", fill="y")
        for i, col_name in enumerate(all_columns):
            var = customtkinter.StringVar(value="on")
            cb = customtkinter.CTkCheckBox(scrollable_frame, text=col_name, variable=var, onvalue="on", offvalue="off")
            cb.grid(row=i, column=0, padx=5, pady=2, sticky="w")
            self.filter_vars[col_name] = var
        center_frame = customtkinter.CTkFrame(parent_frame)
        center_frame.grid(row=0, column=1, padx=10, pady=5, sticky="nsew")
        center_frame.grid_columnconfigure(0, weight=1)
        sort_sub_frame = customtkinter.CTkFrame(center_frame)
        sort_sub_frame.grid(row=0, column=0, padx=5, pady=5, sticky="ew")
        sort_label = customtkinter.CTkLabel(sort_sub_frame, text="Trier par:", font=customtkinter.CTkFont(weight="bold"))
        sort_label.pack(side="left", padx=5)
        numeric_cols = self.original_df.select_dtypes(include=np.number).columns.tolist()
        self.sort_var = customtkinter.StringVar(value=numeric_cols[0] if numeric_cols else "")
        self.sort_combobox = customtkinter.CTkComboBox(sort_sub_frame, variable=self.sort_var, values=numeric_cols, state="readonly")
        self.sort_combobox.pack(side="left", padx=5, expand=True, fill="x")
        self.sort_order_var = customtkinter.StringVar(value="Décroissant")
        self.sort_order_combobox = customtkinter.CTkComboBox(sort_sub_frame, variable=self.sort_order_var, values=["Décroissant", "Croissant"], state="readonly", width=120)
        self.sort_order_combobox.pack(side="left", padx=5)
        group_sub_frame = customtkinter.CTkFrame(center_frame)
        group_sub_frame.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky="ew")
        self.group_var = customtkinter.StringVar(value="off")
        group_checkbox = customtkinter.CTkCheckBox(group_sub_frame, text="Grouper les résultats par 'Modèle'", variable=self.group_var, onvalue="on", offvalue="off", command=self.apply_filters_and_sort)
        group_checkbox.pack(side="left", padx=5)
        self.agg_var = customtkinter.StringVar(value="Meilleur (max)")
        self.agg_menu = customtkinter.CTkOptionMenu(group_sub_frame, variable=self.agg_var, values=["Meilleur (max)", "Moyenne (mean)", "Médiane (median)", "Écart-type (std)"], command=lambda _: self.apply_filters_and_sort())
        self.agg_menu.pack(side="left", padx=5, expand=True, fill="x")
        action_frame = customtkinter.CTkFrame(parent_frame)
        action_frame.grid(row=0, column=2, padx=10, pady=5, sticky="ne")
        apply_button = customtkinter.CTkButton(action_frame, text="Appliquer", command=self.apply_filters_and_sort)
        apply_button.pack(pady=5, padx=5, fill="x")
        reset_button = customtkinter.CTkButton(action_frame, text="Réinitialiser", command=self.reset_view, fg_color="#D32F2F", hover_color="#B71C1C")
        reset_button.pack(pady=5, padx=5, fill="x")

    def setup_treeview(self, parent_frame):
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Custom.Treeview", background="#2b2b2b", foreground="white", rowheight=25, fieldbackground="#2b2b2b", bordercolor="#343638", borderwidth=0)
        style.map('Custom.Treeview', background=[('selected', '#22559b')])
        style.configure("Custom.Treeview.Heading", background="#565b5e", foreground="white", relief="flat", font=('Calibri', 10, 'bold'))
        style.map("Custom.Treeview.Heading", background=[('active', '#3484F0')])
        self.tree = ttk.Treeview(parent_frame, style="Custom.Treeview", selectmode="extended")
        v_scroll = ttk.Scrollbar(parent_frame, orient="vertical", command=self.tree.yview)
        h_scroll = ttk.Scrollbar(parent_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        v_scroll.grid(row=0, column=1, sticky="ns")
        h_scroll.grid(row=1, column=0, sticky="ew")
        parent_frame.grid_rowconfigure(0, weight=1)
        parent_frame.grid_columnconfigure(0, weight=1)

    def populate_tree(self, df: pd.DataFrame):
        for i in self.tree.get_children(): self.tree.delete(i)
        df_display = df.copy()
        for col in df_display.select_dtypes(include=np.number).columns:
            df_display[col] = df_display[col].round(4)
        columns = list(df_display.columns)
        if self.group_var.get() == "on":
            columns.insert(0, df.index.name)
            df_display = df_display.reset_index()
        self.tree["columns"] = columns
        self.tree["show"] = "headings"
        for col in columns:
            self.tree.column(col, anchor=tkinter.CENTER, width=150)
            self.tree.heading(col, text=col, anchor=tkinter.CENTER)
        for index, row in df_display.iterrows():
            self.tree.insert("", tkinter.END, iid=str(index), values=list(row))
        total_rows, displayed_rows = len(self.original_df), len(df)
        self.status_label.configure(text=f"Affichage de {displayed_rows} / {total_rows} résultats.")

    def apply_filters_and_sort(self, _=None):
        temp_df = self.original_df.copy()
        if self.group_var.get() == 'on':
            agg_map = {"Moyenne (mean)": "mean", "Meilleur (max)": "max", "Médiane (median)": "median", "Écart-type (std)": "std"}
            agg_func = agg_map.get(self.agg_var.get(), "mean")
            numeric_cols = temp_df.select_dtypes(include=np.number).columns
            processed_df = temp_df.groupby('Model')[numeric_cols].agg(agg_func)
        else:
            processed_df = temp_df
        sort_col = self.sort_var.get()
        if sort_col in processed_df.columns:
            is_ascending = self.sort_order_var.get() == "Croissant"
            processed_df = processed_df.sort_values(by=sort_col, ascending=is_ascending)
        self.current_display_df = processed_df
        cols_to_show = [col for col, var in self.filter_vars.items() if var.get() == "on"]
        display_cols = [col for col in cols_to_show if col in processed_df.columns]
        if not display_cols and self.group_var.get() == 'off':
            self.populate_tree(pd.DataFrame())
        else:
            self.populate_tree(self.current_display_df[display_cols] if self.group_var.get() == 'off' else self.current_display_df)

    def reset_view(self):
        for var in self.filter_vars.values(): var.set("on")
        numeric_cols = self.original_df.select_dtypes(include=np.number).columns.tolist()
        self.sort_var.set(numeric_cols[0] if numeric_cols else "")
        self.sort_order_var.set("Décroissant")
        self.group_var.set("off")
        self.agg_var.set("Meilleur (max)")
        self.apply_filters_and_sort()
        
    def setup_status_bar(self, parent_frame):
        self.status_label = customtkinter.CTkLabel(parent_frame, text="", anchor="w")
        self.status_label.pack(side="left", padx=10)

    def setup_action_buttons(self, parent_frame):
        parent_frame.grid_columnconfigure((0,1,2), weight=1)
        customtkinter.CTkButton(parent_frame, text="Exporter en CSV", command=self.export_to_csv).grid(row=0, column=0, padx=10, sticky="w")
        customtkinter.CTkButton(parent_frame, text="Infos Modèle(s) Sélectionné(s)", command=self.save_selected_models).grid(row=0, column=1, padx=10)
        customtkinter.CTkButton(parent_frame, text="Fermer", command=self.destroy).grid(row=0, column=2, padx=10, sticky="e")
    
    def export_to_csv(self):
        if not self.tree.get_children():
            messagebox.showwarning("Avertissement", "Le tableau est vide, rien à exporter.")
            return
        
        # Exporter le dataframe actuellement affiché
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if file_path:
            try:
                self.current_display_df.to_csv(file_path, index=False, sep=';', decimal=',')
                messagebox.showinfo("Succès", f"Tableau exporté avec succès vers\n{file_path}")
            except Exception as e:
                messagebox.showerror("Erreur", f"Échec de l'exportation.\nErreur: {e}")


    def save_selected_models(self):
        selected_items = self.tree.selection()
        if not selected_items:
            messagebox.showwarning("Aucune Sélection", "Veuillez sélectionner une ou plusieurs lignes.")
            return
        
        # Si groupé, l'index est le nom du modèle, sinon c'est un entier
        is_grouped = self.group_var.get() == 'on'
        
        info_to_show = []
        for item_id in selected_items:
            if is_grouped:
                model_name = item_id
                info_to_show.append(f"--- Modèle Agrégé: {model_name} ---")
                model_data = self.current_display_df.loc[model_name]
            else:
                original_index = int(item_id)
                model_data = self.original_df.loc[original_index]
                model_id = model_data.get('Model ID', f'Row Index {original_index}')
                info_to_show.append(f"--- Modèle: {model_id} ---")
            
            info_to_show.append(str(model_data.to_dict()))
            info_to_show.append("\n")

        messagebox.showinfo(
            "Information (Simulation)",
            "Si c'était l'application complète, les modèles/données suivants seraient utilisés:\n\n" + "\n".join(info_to_show)
        )


    # ===================================================================
    # SECTION 2: TABLEAU DE BORD D'ANALYSE (Nouvelle conception)
    # ===================================================================
    def setup_dashboard_view_components(self, parent_frame):
        """Crée l'interface du tableau de bord: contrôles à gauche, graph à droite."""
        parent_frame.grid_columnconfigure(1, weight=1)
        parent_frame.grid_rowconfigure(0, weight=1)
        
        # --- Panneau de contrôle à gauche ---
        controls_panel = customtkinter.CTkFrame(parent_frame, width=300)
        controls_panel.grid(row=0, column=0, padx=(0, 10), pady=0, sticky="ns")

        # --- Panneau d'affichage du graphique à droite ---
        self.chart_display_panel = customtkinter.CTkFrame(parent_frame, fg_color="#2b2b2b")
        self.chart_display_panel.grid(row=0, column=1, padx=0, pady=0, sticky="nsew")

        # --- Remplissage du panneau de contrôle ---
        dashboard_type_label = customtkinter.CTkLabel(controls_panel, text="Type d'Analyse", font=customtkinter.CTkFont(weight="bold"))
        dashboard_type_label.pack(pady=(10, 5), padx=10, fill="x")

        self.dashboard_type_var = customtkinter.StringVar(value="Profil de Performance (Radar)")
        dashboard_type_menu = customtkinter.CTkOptionMenu(
            controls_panel,
            variable=self.dashboard_type_var,
            values=["Profil de Performance (Radar)", "Analyse des Compromis (Nuage de points)", "Comparaison Directe (Barres)"],
            command=self.on_dashboard_type_change
        )
        dashboard_type_menu.pack(pady=5, padx=10, fill="x")

        # Créer les cadres pour les contrôles spécifiques, mais les cacher
        self.radar_controls = self.create_radar_controls(controls_panel)
        self.scatter_controls = self.create_scatter_controls(controls_panel)
        self.comparison_controls = self.create_comparison_controls(controls_panel)

    def on_dashboard_type_change(self, _=None):
        """Affiche les bons contrôles et met à jour le graphique."""
        self.radar_controls.pack_forget()
        self.scatter_controls.pack_forget()
        self.comparison_controls.pack_forget()
        
        selected_dashboard = self.dashboard_type_var.get()
        if selected_dashboard == "Profil de Performance (Radar)":
            self.radar_controls.pack(pady=10, padx=10, fill="x", anchor="n")
            self.update_radar_chart()
        elif selected_dashboard == "Analyse des Compromis (Nuage de points)":
            self.scatter_controls.pack(pady=10, padx=10, fill="x", anchor="n")
            self.update_scatter_chart()
        elif selected_dashboard == "Comparaison Directe (Barres)":
            self.comparison_controls.pack(pady=10, padx=10, fill="x", anchor="n")
            self.update_comparison_chart()

    def clear_chart_display_panel(self):
        for widget in self.chart_display_panel.winfo_children():
            widget.destroy()

    # --- Méthodes pour chaque type d'analyse ---

    def create_radar_controls(self, parent):
        frame = customtkinter.CTkFrame(parent, fg_color="transparent")
        label = customtkinter.CTkLabel(frame, text="Choisir le Modèle à profiler")
        label.pack(pady=(10,0))
        self.radar_model_var = customtkinter.StringVar()
        model_menu = customtkinter.CTkOptionMenu(frame, variable=self.radar_model_var, values=list(self.best_models_df['Model']), command=self.update_radar_chart)
        model_menu.pack(pady=5, fill="x")
        if not self.best_models_df.empty: self.radar_model_var.set(self.best_models_df['Model'].iloc[0])
        return frame

    def update_radar_chart(self, _=None):
        self.clear_chart_display_panel()
        model_name = self.radar_model_var.get()
        if not model_name: return
        model_data = self.best_models_df[self.best_models_df['Model'] == model_name].iloc[0]
        
        # Normaliser le temps d'entraînement sur une échelle inversée de 0 à 100
        max_time = self.original_df['time-train'].max()
        time_score = 100 * (1 - model_data.get('time-train', 0) / max_time)
        
        metrics = {'Accuracy': model_data.get('accuracy-test', 0), 'F1-Score': model_data.get('fscore-test', 0), 'Précision': model_data.get('precision-test', 0), 'Rappel': model_data.get('recall-test', 0), 'Rapidité': time_score}
        labels, values = list(metrics.keys()), list(metrics.values())
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        values += values[:1]; angles += angles[:1]

        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        ax.fill(angles, values, color='#3484F0', alpha=0.3)
        ax.plot(angles, values, color='#3484F0', linewidth=2)
        ax.set_yticklabels([])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, size=12)
        ax.set_title(f"Profil de Performance pour: {model_name}\n(Meilleure instance)", size=16, color='white', y=1.1)

        FigureCanvasTkAgg(fig, master=self.chart_display_panel).get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)

    def create_scatter_controls(self, parent):
        frame = customtkinter.CTkFrame(parent, fg_color="transparent")
        metrics = ['accuracy-test', 'fscore-test', 'time-train', 'precision-test', 'recall-test']
        label_x = customtkinter.CTkLabel(frame, text="Axe X"); label_x.pack(pady=(10,0))
        self.scatter_x_var = customtkinter.StringVar(value='accuracy-test')
        customtkinter.CTkOptionMenu(frame, variable=self.scatter_x_var, values=metrics, command=self.update_scatter_chart).pack(pady=5, fill="x")
        label_y = customtkinter.CTkLabel(frame, text="Axe Y"); label_y.pack(pady=(10,0))
        self.scatter_y_var = customtkinter.StringVar(value='time-train')
        customtkinter.CTkOptionMenu(frame, variable=self.scatter_y_var, values=metrics, command=self.update_scatter_chart).pack(pady=5, fill="x")
        return frame

    def update_scatter_chart(self, _=None):
        self.clear_chart_display_panel()
        x_axis, y_axis = self.scatter_x_var.get(), self.scatter_y_var.get()
        if x_axis == y_axis: return
        
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.scatterplot(data=self.original_df, x=x_axis, y=y_axis, hue='Model', size='fscore-test', sizes=(50, 300), palette='viridis', ax=ax)
        ax.set_title(f'Analyse des Compromis : {x_axis.replace("-", " ").title()} vs. {y_axis.replace("-", " ").title()}', size=16)
        ax.legend(title='Modèle', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        FigureCanvasTkAgg(fig, master=self.chart_display_panel).get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)

    def create_comparison_controls(self, parent):
        frame = customtkinter.CTkFrame(parent, fg_color="transparent")
        models = list(self.best_models_df['Model'])
        label1 = customtkinter.CTkLabel(frame, text="Comparer Modèle 1"); label1.pack(pady=(10,0))
        self.comp_model1_var = customtkinter.StringVar(value=models[0] if len(models) > 0 else "")
        customtkinter.CTkOptionMenu(frame, variable=self.comp_model1_var, values=models, command=self.update_comparison_chart).pack(pady=5, fill="x")
        label2 = customtkinter.CTkLabel(frame, text="Avec Modèle 2"); label2.pack(pady=(10,0))
        self.comp_model2_var = customtkinter.StringVar(value=models[1] if len(models) > 1 else "")
        customtkinter.CTkOptionMenu(frame, variable=self.comp_model2_var, values=models, command=self.update_comparison_chart).pack(pady=5, fill="x")
        return frame

    def update_comparison_chart(self, _=None):
        self.clear_chart_display_panel()
        model1, model2 = self.comp_model1_var.get(), self.comp_model2_var.get()
        if not model1 or not model2 or model1 == model2: return

        data_to_compare = self.best_models_df[self.best_models_df['Model'].isin([model1, model2])]
        metrics_to_plot = ['accuracy-test', 'fscore-test', 'precision-test', 'recall-test']
        plot_data_melted = data_to_compare[['Model'] + metrics_to_plot].melt(id_vars='Model', var_name='Métrique', value_name='Score')

        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.barplot(data=plot_data_melted, x='Métrique', y='Score', hue='Model', palette='rocket', ax=ax)
        ax.set_title(f'Comparaison Directe : {model1} vs. {model2}', size=16)
        ax.set_xticklabels([label.get_text().replace('-test', '').title() for label in ax.get_xticklabels()])
        ax.set_ylim(0, 105)
        plt.tight_layout()
        FigureCanvasTkAgg(fig, master=self.chart_display_panel).get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)
class ExperimentSelectionDialog(customtkinter.CTkToplevel):
    def __init__(self, parent, selected_models, memory):
        super().__init__(parent)
        self.parent_app = parent 
        self.title("Configure & Launch Experiment")
        self.geometry("800x550")
        self.grab_set()

        self.selected_models = selected_models
        self.memory = memory
        self.result = None
        self.config_checkboxes = {}

 
        self.experiment_configs = {}
        for model_key in self.selected_models:
            profiles = self.memory.get_model_params(model_key)
            if profiles:
                self.experiment_configs[model_key] = copy.deepcopy(profiles)

        self.create_ui()

    def create_ui(self):
        self.label = customtkinter.CTkLabel(self, text="Select and configure tasks for your experiment:", font=customtkinter.CTkFont(weight="bold"))
        self.label.pack(pady=10, padx=20)

        self.scrollable_frame = customtkinter.CTkScrollableFrame(self)
        self.scrollable_frame.pack(pady=10, padx=20, fill="both", expand=True)

        for model_key in self.selected_models:
            model_frame = customtkinter.CTkFrame(self.scrollable_frame)
            model_frame.pack(pady=5, padx=5, fill="x", expand=True)

            model_label = customtkinter.CTkLabel(model_frame, text=model_key, font=customtkinter.CTkFont(weight="bold"))
            model_label.pack(anchor="w", padx=10, pady=(5, 5))

            profiles = self.experiment_configs.get(model_key, {})
            if not profiles:
                no_config_label = customtkinter.CTkLabel(model_frame, text="  No configurations found.", text_color="gray")
                no_config_label.pack(anchor="w", padx=20, pady=2)
                continue

            self.config_checkboxes[model_key] = {}
            for profile_name in profiles.keys():
                # Un sous-frame pour chaque ligne de profil
                profile_frame = customtkinter.CTkFrame(model_frame, fg_color="transparent")
                profile_frame.pack(fill="x", padx=20, pady=2)
                profile_frame.grid_columnconfigure(1, weight=1) # Pour que le nom du profil s'étende

                # Checkbox pour inclure/exclure
                var = tkinter.BooleanVar(value=True)
                cb = customtkinter.CTkCheckBox(profile_frame, text="", variable=var)
                cb.grid(row=0, column=0, padx=(0, 5))
                self.config_checkboxes[model_key][profile_name] = var
                
                # Label avec le nom du profil
                profile_label = customtkinter.CTkLabel(profile_frame, text=profile_name)
                profile_label.grid(row=0, column=1, sticky="w")

                # Bouton "Configurer"
                config_btn = customtkinter.CTkButton(
                    profile_frame,
                    text="Configure",
                    width=100,
                    # Le lambda capture les clés du modèle et du profil pour ce bouton spécifique
                    command=lambda mk=model_key, pn=profile_name: self.open_single_config_editor(mk, pn)
                )
                config_btn.grid(row=0, column=2, padx=10)

        # Boutons d'action en bas
        self.button_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        self.button_frame.pack(pady=10, fill="x", side="bottom")

        self.launch_button = customtkinter.CTkButton(self.button_frame, text="Launch Experiment", command=self.launch_experiment)
        self.launch_button.pack(side="right", padx=20, pady=5)

        self.cancel_button = customtkinter.CTkButton(self.button_frame, text="Cancel", command=self.cancel, fg_color="gray")
        self.cancel_button.pack(side="right", padx=10, pady=5)

    def open_single_config_editor(self, model_key, profile_name):
        print(f"Opening config editor for {model_key} -> {profile_name}")
        
        # Récupérer la configuration TEMPORAIRE de la session actuelle
        config_to_edit = self.experiment_configs[model_key][profile_name]

        # On ouvre la fenêtre de configuration existante mais en mode "édition temporaire"
        # On lui passe directement la configuration à modifier.
        # NOTE : Cela suppose que vous adaptez HyperparameterConfigDialog (voir Étape 2)
        dialog = HyperparameterConfigDialog(
            self, 
            model_key, 
            self.parent_app.memory, # On passe la mémoire pour la logique de sauvegarde si besoin
            profile_name,
            initial_config=config_to_edit, # On injecte la configuration
            mode='temporary_edit' # Un mode pour changer le comportement des boutons (ex: "Apply" au lieu de "Save")
        )
        self.wait_window(dialog)

        # Après la fermeture de la fenêtre d'édition, on met à jour notre config temporaire
        if hasattr(dialog, 'result') and dialog.result:
            action = dialog.result.get("action")
            if action in ["save", "save_and_run", "apply"]: # "save_and_run" agit comme "apply" ici
                updated_config = dialog.result["data"]["params_dict"][profile_name]
                print(f"Configuration for {model_key}/{profile_name} updated for this experiment.")
                self.experiment_configs[model_key][profile_name] = updated_config

    def launch_experiment(self):
        tasks = []
        for model_key, profile_vars in self.config_checkboxes.items():
            for profile_name, var in profile_vars.items():
                if var.get():
                    task = {
                        "model_key": model_key,
                        "model_ui_name": self.parent_app.models_config[model_key]["name"],
                        "profile_name": profile_name,
                        "config": self.experiment_configs[model_key][profile_name]
                    }
                    tasks.append(task)
        
        self.result = tasks
        self.destroy()

    def cancel(self):
        self.result = None
        self.destroy()



class HyperparameterConfigDialog(customtkinter.CTkToplevel):
    def __init__(self, parent, model_name, memory, config_profile_key, initial_config=None, mode='permanent_save'):
        super().__init__(parent)
        # self.memory = Memory()
        self.parent_app = parent # To access things like status_label if needed
        self.model_name = model_name
        self.memory = memory # Use the passed memory instance
        self.config_being_edited_key = config_profile_key
        self.mode = mode       
        self.result = None
        self.param_widgets = {}
        self.is_closing = False

   

        self.title(f"Config Hyperparameters - {model_name}")
        self.geometry("600x700") # Might need more space
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        try:
            all_profiles_for_model = self.memory.get_model_params(self.model_name)
            # self.config_being_edited_key = config_profile_key
            config_data = None
            # Si une configuration est injectée directement (depuis ExperimentSelectionDialog)
            if initial_config is not None:
                print("HyperparameterConfigDialog: Initializing with provided 'initial_config'.")
                config_data = initial_config
            # Sinon, on utilise l'ancien comportement (depuis configure_hyperparameters)
            else:
                print("HyperparameterConfigDialog: No initial_config, fetching from memory.")
                # current_params_for_model_type will be like self.memory.cnn_params
                # all_profiles_for_model  = self.memory.get_model_params(self.model_name)

            if not all_profiles_for_model or self.config_being_edited_key not in all_profiles_for_model:
                tkinter.messagebox.showerror("Error", f"No base configurations found for {self.model_name}", parent=self)
                self.after(0, self.safe_destroy)
                return
            
            if config_data is None:
                config_data = all_profiles_for_model[self.config_being_edited_key]

            if isinstance(config_data, (DictConfig, ListConfig)):

                self.config_to_display_and_edit = OmegaConf.to_container(config_data, resolve=True, structured_cfg_mode=SCMode.DICT_CONFIG)
            else:
                self.config_to_display_and_edit = copy.deepcopy(config_data)


            self.title(f"Config: {model_name} (Profile: {self.config_being_edited_key})")
            self.setup_ui()

        except Exception as e:
            print(f"Error initializing dialog for {model_name}: {e}")
            traceback.print_exc()
            tkinter.messagebox.showerror("Initialization Error", f"Failed to initialize dialog: {e}", parent=self)
            self.safe_destroy()

    def on_closing(self):
        if not self.is_closing:
            self.is_closing = True
            self.result = None # Indicate cancellation
            self.safe_destroy()

    def safe_destroy(self):
        try:
            if self.winfo_exists():
                self.grab_release()
                self.destroy()
        except Exception as e:
            print(f"Error during dialog destruction: {e}")

    def setup_ui(self):
        title_label = customtkinter.CTkLabel(self, text=f"Configure: {self.model_name} (Profile: {self.config_being_edited_key})",
                                             font=customtkinter.CTkFont(size=18, weight="bold"))
        title_label.pack(pady=(10,0))

        info_label = customtkinter.CTkLabel(self, text="Edit parameters below. Lists in config are often single choices or single values.",
                                             font=customtkinter.CTkFont(size=10), wraplength=680)
        info_label.pack(pady=(0,10))


        self.scrollable_frame = customtkinter.CTkScrollableFrame(self, label_text="Parameters")
        self.scrollable_frame.pack(pady=10, padx=10, fill="both", expand=True)

        if not isinstance(self.config_to_display_and_edit, dict):
            error_label = customtkinter.CTkLabel(self.scrollable_frame, 
                                                 text=f"Error: Configuration for profile '{self.config_being_edited_key}' is not a dictionary.",
                                                 text_color="red")
            error_label.pack(pady=20)
        else:
            # Recursively create widgets for the configuration
            self.recursive_create_widgets(self.scrollable_frame, self.config_to_display_and_edit, [])

        # Buttons
        button_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        button_frame.pack(pady=15, padx=10, fill="x", side="bottom")

        if self.mode == 'temporary_edit':
            # On ne veut qu'un bouton "Apply" et "Cancel"
            apply_button = customtkinter.CTkButton(button_frame, text="Apply Changes", command=self.apply_temporary_changes, height=35)
            apply_button.pack(side="left", padx=5, expand=True)       

        else:
            save_and_run_button = customtkinter.CTkButton(button_frame, text="Save and Run", command=self.save_and_run, height=35)
            save_and_run_button.pack(side="left", padx=(0, 5), expand=True)
            
            save_button = customtkinter.CTkButton(button_frame, text="Save and Close", command=self.save_and_close, height=35)
            save_button.pack(side="left", padx=5, expand=True)
            
        cancel_button = customtkinter.CTkButton(button_frame, text="Cancel", command=self.cancel, fg_color="gray", height=35)
        cancel_button.pack(side="right", padx=(5, 0), expand=True)

    def apply_temporary_changes(self):
        if self.is_closing: return

       
        updated_params_package = self._collect_and_validate_parameters() 
        if updated_params_package is None: 
            return # La validation a échoué, la popup d'erreur a déjà été montrée.

        # On prépare le résultat pour le ExperimentSelectionDialog
        self.result = {
            # L'action "apply" sera interprétée par le dialogue parent
            "action": "apply",
            "data": {
                # On retourne le package complet des paramètres pour ce type de modèle
                "params_dict": updated_params_package,
                # On précise quelle clé de profil a été éditée
                "config_profile_key": self.config_being_edited_key
            }
        }
        print(f"Temporary changes applied for {self.model_name} (profile: {self.config_being_edited_key})")
        self.is_closing = True
        self.safe_destroy()

    def recursive_create_widgets(self, ui_parent, current_data_dict, path_to_current_dict):
        for key, value in current_data_dict.items():
            display_key = str(key).replace("_", " ").title() 
            current_path_list = path_to_current_dict + [str(key)]

            if isinstance(value, dict):
                font_weight = "bold" if not path_to_current_dict else "normal" 
                group_frame = customtkinter.CTkFrame(ui_parent)
                group_frame.pack(pady=5, padx=5, fill="x", expand=True)
                group_label = customtkinter.CTkLabel(group_frame, text=f"{display_key}:", 
                                                     font=customtkinter.CTkFont(weight=font_weight, size=13 if path_to_current_dict else 14))
                group_label.pack(anchor="w", padx=10, pady=(5, 2))
                self.recursive_create_widgets(group_frame, value, path_to_current_dict + [str(key)])
            else:
                widget_path_key = "_DELIM_".join(current_path_list)
                self.create_parameter_widget(ui_parent, widget_path_key, display_key, value, str(key),  current_path_list)


    def create_parameter_widget(self, parent_widget, widget_key, param_display_name, param_value, original_param_key,  actual_path_list):
        param_frame = customtkinter.CTkFrame(parent_widget, fg_color="transparent")
        param_frame.pack(pady=2, padx=10, fill="x")

        param_label = customtkinter.CTkLabel(param_frame, text=f"{param_display_name}:", anchor="w")
        param_label.pack(side="left", padx=(5, 10), fill="x", expand=True)

        actual_value_for_widget = param_value
        is_list_in_config = isinstance(param_value, list)
        
        if is_list_in_config:
            actual_value_for_widget = param_value[0] if param_value else ""

        original_type = type(actual_value_for_widget)
        widget = None
        var = None

        # Use original_param_key for lookup in hyperparameter_options
        # This key is the true key from the config dict, not the display_key
        if original_param_key in self.memory.hyperparameter_options:
            options = self.memory.hyperparameter_options[original_param_key]
            current_val_str = str(actual_value_for_widget)
            str_options = [str(opt) for opt in options]
            
            # Ensure current_val_str is one of the str_options
            if current_val_str not in str_options:
                 # Try to find a direct match if types were an issue (e.g. True vs "True")
                 if actual_value_for_widget in options:
                     current_val_str = str(actual_value_for_widget)
                 elif str_options: # Default to first option if no match
                     current_val_str = str_options[0]
                 # else: current_val_str remains as is, or could be "" if str_options is empty

            var = customtkinter.StringVar(value=current_val_str)
            widget = customtkinter.CTkOptionMenu(param_frame, variable=var, values=str_options, width=150)
            if options: original_type = type(options[0]) # Type of elements in options list

        elif isinstance(actual_value_for_widget, bool):
            var = customtkinter.BooleanVar(value=actual_value_for_widget)
            widget = customtkinter.CTkSwitch(param_frame, variable=var, text="")
            original_type = bool
        
        elif isinstance(actual_value_for_widget, (int, float)):
            var = customtkinter.StringVar(value=str(actual_value_for_widget))
            widget = customtkinter.CTkEntry(param_frame, textvariable=var, width=150)
        
        else: # Default to string Entry
            var = customtkinter.StringVar(value=str(actual_value_for_widget))
            widget = customtkinter.CTkEntry(param_frame, textvariable=var, width=150)
            original_type = str

        if widget and var:
            widget.pack(side="right", padx=5, pady=2)
            self.param_widgets[widget_key] = {
                "widget": widget, 
                "var": var, 
                "original_type": original_type,
                "is_list_in_config": is_list_in_config,
                "options_list_if_menu": self.memory.hyperparameter_options.get(original_param_key),
                "path_list": actual_path_list
            }
        else:
            print(f"Warning: Could not create widget for {param_display_name} (value: {param_value})")
    

    def _collect_and_validate_parameters(self):
        all_model_configs_orig = self.memory.get_model_params(self.model_name)
        if not all_model_configs_orig:
             tkinter.messagebox.showerror("Error", f"Base config for {self.model_name} not found during save.", parent=self)
             return None
        
        if isinstance(all_model_configs_orig, (DictConfig, ListConfig)):
            all_model_configs_py = OmegaConf.to_container(all_model_configs_orig, resolve=True, structured_cfg_mode=SCMode.DICT_CONFIG)
        else: 
            all_model_configs_py = copy.deepcopy(all_model_configs_orig)

        if self.config_being_edited_key not in all_model_configs_py:
            tkinter.messagebox.showerror("Error", f"Profile key '{self.config_being_edited_key}' not found.", parent=self)
            return None

        config_profile_to_update = all_model_configs_py[self.config_being_edited_key]
        if not isinstance(config_profile_to_update, dict): 
            tkinter.messagebox.showerror("Error", f"Profile '{self.config_being_edited_key}' is not a dictionary.", parent=self)
            return None

        validation_passed = True
        for widget_dict_key_str, info in self.param_widgets.items():
            try:
                value_str_or_bool = info["var"].get() 
                original_type = info["original_type"]
                is_list_in_config = info["is_list_in_config"]
                options_list = info.get("options_list_if_menu")
                path_list_for_param = info["path_list"] 
                
                converted_value = None
                # ... (type conversion logic - keep as is) ...
                if original_type == bool:
                    if isinstance(info["var"], customtkinter.StringVar): 
                        converted_value = (str(value_str_or_bool).lower() == "true")
                    else: 
                        converted_value = bool(value_str_or_bool)
                elif original_type == int:
                    converted_value = int(str(value_str_or_bool)) 
                elif original_type == float:
                    converted_value = float(str(value_str_or_bool))
                elif options_list is not None: 
                    matched_option = next((opt for opt in options_list if str(opt) == str(value_str_or_bool)), None)
                    converted_value = matched_option if matched_option is not None else str(value_str_or_bool)
                else: 
                    converted_value = str(value_str_or_bool)

                current_level = config_profile_to_update 
                
                for i, key_part_str in enumerate(path_list_for_param[:-1]): 
                    actual_key_to_use = key_part_str 
                    
                    try:
                        key_part_int = int(key_part_str)
                        if key_part_int in current_level and key_part_str not in current_level:
                            actual_key_to_use = key_part_int

                    except ValueError:
                        pass

                    if actual_key_to_use not in current_level or not isinstance(current_level[actual_key_to_use], dict):
                        error_path_str = " -> ".join(path_list_for_param[:i+1])
                        raise KeyError(f"Path key '{actual_key_to_use}' (from path part '{key_part_str}') missing or not a dict in config structure at '{error_path_str}' for widget {widget_dict_key_str}")
                    
                    current_level = current_level[actual_key_to_use]
                

                param_final_key_str = path_list_for_param[-1]
                actual_param_final_key = param_final_key_str
                try:
                    param_final_key_int = int(param_final_key_str)
 
                    if param_final_key_int in current_level and param_final_key_str not in current_level:
                         actual_param_final_key = param_final_key_int
                except ValueError:
                    pass  

                if is_list_in_config:
                    current_level[actual_param_final_key] = [converted_value]
                else:
                    current_level[actual_param_final_key] = converted_value

            except ValueError as ve:
                param_display_name_for_error = widget_dict_key_str.replace("_DELIM_", " -> ")
                tkinter.messagebox.showerror("Type Error", f"Invalid value for '{param_display_name_for_error}': '{value_str_or_bool}'. Expected {original_type.__name__}.", parent=self)
                validation_passed = False
                break 
            except KeyError as ke:
                param_display_name_for_error = widget_dict_key_str.replace("_DELIM_", " -> ")
                tkinter.messagebox.showerror("Structure Error", f"Error updating parameter '{param_display_name_for_error}': {ke}", parent=self)
                validation_passed = False
                break
            except Exception as e:
                param_display_name_for_error = widget_dict_key_str.replace("_DELIM_", " -> ")
                print(f"Error processing widget {param_display_name_for_error}: {e}")
                traceback.print_exc()
                tkinter.messagebox.showerror("Processing Error", f"Error processing {param_display_name_for_error}: {e}", parent=self)
                validation_passed = False
                break
        
        if not validation_passed:
            return None
        
        all_model_configs_py[self.config_being_edited_key] = config_profile_to_update
        
        if isinstance(all_model_configs_orig, (DictConfig, ListConfig)):
            print("Updated model config (will be OmegaConf):")
            from pprint import pprint 
            pprint(all_model_configs_py)
            return OmegaConf.create(all_model_configs_py)
        else:
            print("Updated model config (Python dict):")
            from pprint import pprint
            pprint(all_model_configs_py)
            return all_model_configs_py


    def save_and_close(self):
        if self.is_closing: return
        
        updated_params_package = self._collect_and_validate_parameters() 
        if updated_params_package is None: 
            return 

        try:
            self.memory.update_model_params(self.model_name, updated_params_package)
            self.result = {"action": "save_and_close", "model_name": self.model_name, 
                           "data": {"params_dict": updated_params_package, 
                                    "config_profile_key": self.config_being_edited_key}}
            print(f"Configuration saved for {self.model_name} (profile: {self.config_being_edited_key})")
            
            if hasattr(self.parent_app, 'status_label'):
                 self.parent_app.status_label.configure(text=f"Config for {self.model_name} (profile {self.config_being_edited_key}) saved.")

            self.is_closing = True
            self.safe_destroy()
        except Exception as e:
            print(f"Error during final save operation: {e}")
            traceback.print_exc()
            tkinter.messagebox.showerror("Save Error", f"An error occurred during save: {e}", parent=self)

    def save_and_run(self):
        if self.is_closing: return
        
        updated_params_package = self._collect_and_validate_parameters()
        if updated_params_package is None:
            return
            
        try:
            self.memory.update_model_params(self.model_name, updated_params_package) 
            self.result = {"action": "save_and_run", "model_name": self.model_name,
                           "data": {"params_dict": updated_params_package, 
                                    "config_profile_key": self.config_being_edited_key}}
            print(f"Configuration saved for {self.model_name} (profile: {self.config_being_edited_key}). Will run.")

            if hasattr(self.parent_app, 'status_label'):
                 self.parent_app.status_label.configure(text=f"Config for {self.model_name} (profile {self.config_being_edited_key}) saved. Ready to run.")

            self.is_closing = True
            self.safe_destroy()
        except Exception as e:
            print(f"Error during save for run: {e}")
            traceback.print_exc()
            tkinter.messagebox.showerror("Save Error", f"An error occurred preparing to run: {e}", parent=self)

    def cancel(self):
        self.on_closing()


class HyperparameterSelectionDialog(customtkinter.CTkToplevel):
    """
    A dialog to let the user select which hyperparameters to optimize.
    It displays the base configuration and allows ticking checkboxes for each parameter.
    """
    def __init__(self, parent, model_name, base_config_dict):
        super().__init__(parent)
        self.model_name = model_name
        self.base_config = base_config_dict
        self.result = None  # Will store the list of keys to optimize
        self.checkbox_widgets = {}

        self.title(f"Select Hyperparameters to Optimize - {model_name}")
        self.geometry("600x700")
        self.grab_set()

        self.setup_ui()

    def setup_ui(self):
        title_label = customtkinter.CTkLabel(self, text=f"Select Parameters to Optimize for {self.model_name}",
                                             font=customtkinter.CTkFont(size=18, weight="bold"))
        title_label.pack(pady=(10, 0))

        info_label = customtkinter.CTkLabel(self, text="Check the boxes for the parameters you want the optimizer to search.",
                                             font=customtkinter.CTkFont(size=10), wraplength=580)
        info_label.pack(pady=(0, 10))

        self.scrollable_frame = customtkinter.CTkScrollableFrame(self, label_text="Available Hyperparameters")
        self.scrollable_frame.pack(pady=10, padx=10, fill="both", expand=True)

        if not isinstance(self.base_config, dict):
            error_label = customtkinter.CTkLabel(self.scrollable_frame, text="Error: Base configuration is not a dictionary.", text_color="red")
            error_label.pack(pady=20)
        else:
            # Recursively create checkboxes for each parameter
            self.recursive_create_checkboxes(self.scrollable_frame, self.base_config, [])

        # Buttons
        button_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        button_frame.pack(pady=15, padx=10, fill="x", side="bottom")
        
        ok_button = customtkinter.CTkButton(button_frame, text="Confirm Selection", command=self.on_confirm, height=35)
        ok_button.pack(side="left", padx=5, expand=True)
        
        cancel_button = customtkinter.CTkButton(button_frame, text="Cancel", command=self.on_cancel, fg_color="gray", height=35)
        cancel_button.pack(side="right", padx=5, expand=True)

    def recursive_create_checkboxes(self, ui_parent, current_data_dict, path_to_current_dict):
        for key, value in current_data_dict.items():
            display_key = str(key).replace("_", " ").title()
            current_path_list = path_to_current_dict + [str(key)]

            if isinstance(value, dict):
                # Create a frame for the group to keep it organized
                group_frame = customtkinter.CTkFrame(ui_parent)
                group_frame.pack(pady=5, padx=5, fill="x", expand=True)
                group_label = customtkinter.CTkLabel(group_frame, text=f"{display_key}:", 
                                                     font=customtkinter.CTkFont(weight="bold", size=13))
                group_label.pack(anchor="w", padx=10, pady=(5, 2))
                self.recursive_create_checkboxes(group_frame, value, current_path_list)
            else:
                # This is a leaf node (an actual hyperparameter)
                widget_path_key = "_DELIM_".join(current_path_list)
                self.create_parameter_checkbox(ui_parent, widget_path_key, display_key, value)

    def create_parameter_checkbox(self, parent_widget, widget_key, param_display_name, param_value):
        param_frame = customtkinter.CTkFrame(parent_widget, fg_color="transparent")
        param_frame.pack(pady=2, padx=10, fill="x")

        # The value from the base config is just for display
        display_value = f" (Default: {param_value[0] if isinstance(param_value, list) else param_value})"
        
        var = tkinter.BooleanVar(value=False) # Default to not optimizing
        checkbox = customtkinter.CTkCheckBox(param_frame, text=f"{param_display_name}{display_value}", variable=var)
        checkbox.pack(side="left", padx=5, pady=2)
        
        self.checkbox_widgets[widget_key] = var

    def on_confirm(self):
        # Collect all keys where the checkbox is ticked
        self.result = [key for key, var in self.checkbox_widgets.items() if var.get()]
        print(f"Hyperparameters selected for optimization: {self.result}")
        self.destroy()

    def on_cancel(self):
        self.result = None
        self.destroy()

    def get_selection(self):
        self.master.wait_window(self)
        return self.result


class MultiInputDialog(customtkinter.CTkToplevel):
    
    def __init__(self, master=None, title="Input", inputs=None):
        
        super().__init__(master)
        
        self.inputs = inputs if inputs is not None else []
        self._entries = {}
        self._result = None

        self.title(title)
        self.lift()      # Mettre la fenêtre au premier plan
        self.grab_set()  # Rendre la fenêtre modale (bloquer les autres fenêtres)
        
        main_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        main_frame.pack(padx=20, pady=20, expand=True, fill="both")

        # Créer les champs de saisie dynamiquement
        for i, (label_text, placeholder) in enumerate(self.inputs):
            label = customtkinter.CTkLabel(main_frame, text=label_text)
            label.grid(row=i, column=0, padx=5, pady=10, sticky="w")
            
            entry = customtkinter.CTkEntry(main_frame, placeholder_text=placeholder, width=150)
            entry.grid(row=i, column=1, padx=5, pady=10, sticky="e")
            self._entries[label_text] = entry # Stocker la référence à l'entrée

        # Créer les boutons OK et Cancel
        button_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        button_frame.pack(pady=10, padx=20, fill="x")
        
        ok_button = customtkinter.CTkButton(button_frame, text="OK", command=self._on_ok)
        ok_button.pack(side="right", padx=5)
        
        cancel_button = customtkinter.CTkButton(button_frame, text="Cancel", command=self._on_cancel, fg_color="gray")
        cancel_button.pack(side="right", padx=5)
        
        # Mettre le focus sur le premier champ d'entrée
        if self._entries:
            first_entry_key = list(self._entries.keys())[0]
            self._entries[first_entry_key].focus_set()
            
        # Gérer la touche Entrée pour valider
        self.bind("<Return>", self._on_ok)

    def _on_ok(self, event=None):
        self._result = {}
        for label, entry in self._entries.items():
            self._result[label] = entry.get()
        self.destroy() # Fermer la fenêtre

    def _on_cancel(self):
        self._result = None
        self.destroy()

    def get_input(self):
         
        self.master.wait_window(self)
        return self._result


class ModelSelectionApp(customtkinter.CTk):
    def __init__(self):
        super().__init__()
        self.title("Model Selection & Optimization")
        self.geometry("1080x720") 

        self.protocol("WM_DELETE_WINDOW", self.on_closing) 
        self.backend = DeepLearningBackend(1, 1) 
        self.memory = Memory()
        self.datasets_register = self.memory.data

        self.last_run_results_df = None
        self.n_trials = None
        self.epochs = None
        self.checkbox_vars = {}
        self.models_config = self._get_models_config()
        self.setup_ui()

    def on_closing(self):
        """Handle window closing event."""
        print("Closing application...")
        self.destroy()

    def _get_models_config(self):
        return {
            "MLP": {"name": "MLP", "full_name": "MultiLayer Perceptron (MLP)", "group": "General"},
            "CNN": {"name": "CNN", "full_name": "Convolutional Neural Network (CNN)", "group": "General"},
            "RNN": {"name": "RNN", "full_name": "Recurrent Neural Networks (RNN)", "group": "General"},
            "LSTM": {"name": "LSTM", "full_name": "Long Short-Term Memory (LSTM)", "group": "General"},
            "Autoencoder": {"name": "Autoencoder", "full_name": "Autoencoder Classifier", "group": "General"},
            "TabNet": {"name": "TabNet", "full_name": "Attentive Interpretable Tabular Learning (TabNet)", "group": "Attention/Transformer"},
            "TabTransformer": {"name": "TabTransformer", "full_name": "Tabular Data Modeling Using Contextual Embeddings (TabTransformer)", "group": "Attention/Transformer"},
            "FTTransformer": {"name": "FTTransformer", "full_name": "(Feature Tokenizer + Transformer) FT Transformer", "group": "Attention/Transformer"},  
            "TabPFN": {"name": "TabPFN", "full_name": "Tabular Foundation Model (TabPFN)", "group": "Attention/Transformer"},
            "Wide and Deep": {"name": "Wide and Deep", "full_name": "Wide and Deep Model", "group": "Hybrid/Specialized"},  
            "DANet": {"name": "DANet", "full_name": " Deep Abstract Networks (DANet)  ", "group": "Hybrid/Specialized"},
            "AutoInt": {"name": "AutoInt", "full_name": "Automatic Feature Interaction Learning (AutoInt) ", "group": "Hybrid/Specialized"},
            "Node Classifier": {"name": "Node Classifier", "full_name": "Node (Neural Oblivious Decision Ensembles)", "group": "Graph"},  
            "GATE": {"name": "GATE", "full_name": "Gate Classifier", "group": "Graph"},
            "Category Embedding": {"name": "Category Embedding", "full_name": "Category Embedding Classifier", "group": "Hybrid/Specialized"},
            "GANDALF": {"name": "GANDALF", "full_name": "Gated Adaptive Network (GANDALF)", "group": "Hybrid/Specialized"},

        }

    def setup_ui(self):
        self.selection_frame = customtkinter.CTkFrame(self)
        self.selection_frame.pack(pady=10, padx=10, fill="both", expand=True)
        self.scrollable_frame = customtkinter.CTkScrollableFrame(self.selection_frame, label_text="Select Tabular Models")
        self.scrollable_frame.pack(pady=10, padx=10, fill="both", expand=True)
        self.create_grouped_checkboxes(parent_widget=self.scrollable_frame)
        self.bottom_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        self.bottom_frame.pack(side="bottom", pady=(5, 10), padx=20, fill="x")

        self.bottom_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)
        self.bottom_frame.grid_columnconfigure(0, weight=1)
        self.bottom_frame.grid_columnconfigure(1, weight=1)
        self.bottom_frame.grid_columnconfigure(2, weight=1) 



        self.run_button = customtkinter.CTkButton(self.bottom_frame, text="Run Experiment...", command=self.open_experiment_dialog)
        self.run_button.grid(row=0, column=0, padx=(0, 5), pady=5, sticky="ew")

        self.config_button = customtkinter.CTkButton(self.bottom_frame, text="Configurer Hyperparamètres", command=self.configure_hyperparameters)
        # self.config_button.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        
        self.optimize_button = customtkinter.CTkButton(self.bottom_frame, text="Optimize Selected", command=self.optimize_selected_models)
        self.optimize_button.grid(row=0, column=1, padx=(5, 0), pady=5, sticky="ew")
        
        self.status_label = customtkinter.CTkLabel(self.bottom_frame, text="Ready. Select models and choose an action.", wraplength=750)  
        self.status_label.grid(row=1, column=0, columnspan=3, padx=5, pady=(5, 0), sticky="ew")


        self.view_results_button = customtkinter.CTkButton(self.bottom_frame, text="View Last Results",command=self.view_results,state="disabled" )
        self.view_results_button.grid(row=0, column=3, padx=(5, 0), pady=5, sticky="ew")


        self.status_label = customtkinter.CTkLabel(self.bottom_frame, text="Ready. Select models and choose an action.", wraplength=750)  
        self.status_label.grid(row=1, column=0, columnspan=4, padx=5, pady=(5, 0), sticky="ew")

    def view_results(self):
        """Opens a new window to display the last run's results."""
        if self.last_run_results_df is not None and not self.last_run_results_df.empty:
            ResultsDisplayWindow(self, self.last_run_results_df)
        else:
            tkinter.messagebox.showinfo("No Results", "There are no results from the last run to display.", parent=self)

    def open_experiment_dialog(self):
        selected_keys = self.get_selected_models()
        if not selected_keys:
            tkinter.messagebox.showwarning("No Selection", "Please select at least one model.", parent=self)
            return
        
        # Ouvre la fenêtre de dialogue
        dialog = ExperimentSelectionDialog(self, selected_keys, self.memory)
        self.wait_window(dialog) # Attend que la fenêtre soit fermée

        if dialog.result:
            tasks_to_run = dialog.result
            if not tasks_to_run:
                self.status_label.configure(text="No configurations selected for the experiment.")
                return
                
            # Lancer l'entraînement dans un thread séparé pour ne pas geler l'UI
            self.run_button.configure(state="disabled", text="Running...")
            self.optimize_button.configure(state="disabled")
            self.config_button.configure(state="disabled")
            self.status_label.configure(text=f"Launching experiment with {len(tasks_to_run)} task(s)...")

            # Créer et démarrer le thread
            thread = threading.Thread(target=self.run_experiment_background, args=(tasks_to_run,))
            thread.daemon = True # Permet de fermer l'app même si le thread tourne
            thread.start()

    
    def run_experiment_background(self, tasks):
        try:
            print("--- Starting Experiment ---")
            pprint(tasks)
            
            # Le backend doit maintenant accepter cette nouvelle structure de "tâches"
            df_metrics = self.backend.run_experiment(tasks)

            self.last_run_results_df = df_metrics 

            print("\n=============== Experiment Results ================")
            if df_metrics is not None and not df_metrics.empty:
                print(df_metrics.to_string())
                self.status_label.configure(text=f"Experiment complete. {len(df_metrics)} results in terminal.")
            else:
                print("Backend did not return any results.")
                self.status_label.configure(text="Experiment finished, but no results were returned.")
            print("==================================================")

        except Exception as e:
            print(f"An error occurred during the experiment: {e}")
            traceback.print_exc()
            self.status_label.configure(text=f"Error during experiment: {e}")
            # Optionnel : afficher une popup d'erreur
            # self.after(0, lambda: tkinter.messagebox.showerror("Execution Error", f"An error occurred:\n{e}", parent=self))
        finally:
            # Réactiver les boutons (en s'assurant que c'est fait dans le thread principal de l'UI)
            self.after(0, self.enable_ui_after_run)


    def enable_ui_after_run(self):
        self.run_button.configure(state="normal", text="Run Experiment...")
        self.optimize_button.configure(state="normal")
        self.config_button.configure(state="normal")
        if self.last_run_results_df is not None and not self.last_run_results_df.empty:
            self.view_results_button.configure(state="normal")
        else:
            self.view_results_button.configure(state="disabled")

    def create_grouped_checkboxes(self, parent_widget):
        groups = {
            "General": "General Deep Learning Approaches",
            "Attention/Transformer": "Attention & Transformer-Based Models",
            "Hybrid/Specialized": "Hybrid & Specialized Models",
            "Graph": "Graph-Inspired Models"
        }
        for group_key, group_title in groups.items():
            group_frame = customtkinter.CTkFrame(parent_widget)
            group_frame.pack(pady=5, padx=5, fill="x", anchor="n")
            group_label = customtkinter.CTkLabel(group_frame, text=group_title, font=customtkinter.CTkFont(weight="bold"))
            group_label.pack(pady=(5, 5), padx=15, anchor="w")
            models_in_group = {k: v for k, v in self.models_config.items() if v.get("group") == group_key}
            if not models_in_group: continue
            for model_key, model_info in models_in_group.items():
                self.checkbox_vars[model_key] = tkinter.BooleanVar()
                checkbox = customtkinter.CTkCheckBox(
                    group_frame,
                    text=model_info["full_name"], 
                    variable=self.checkbox_vars[model_key],
                )
                checkbox.pack(anchor="w", padx=30, pady=2)


    def configure_hyperparameters(self):
        self.config_button.configure(state="disabled")
        try:
            selected_keys = self.get_selected_models()
            if not selected_keys:
                tkinter.messagebox.showwarning("Aucune Sélection", "Veuillez sélectionner au moins un modèle.", parent=self)
                return
            if len(selected_keys) == 1:
                model_name = selected_keys[0]
                self._open_single_model_config(model_name)
            else:
                self._open_model_selection_dialog(selected_keys)
        except Exception as e:
            print(f"Erreur dans configure_hyperparameters: {e}")
            traceback.print_exc()
            tkinter.messagebox.showerror("Erreur", f"Une erreur est survenue: {str(e)}", parent=self)
        finally:
            self.after(100, lambda: self.config_button.configure(state="normal"))


    def _open_single_model_config(self, model_name):
        """Ouvre la configuration pour un seul modèle, avec sélection de profil."""
        try:
            model_configs_all_profiles = self.memory.get_model_params(model_name) 
            if not model_configs_all_profiles or not isinstance(model_configs_all_profiles, dict):
                tkinter.messagebox.showinfo("Info", f"Aucune configuration de base (ou format incorrect) trouvée pour {model_name}", parent=self)
                self.status_label.configure(text=f"No base config for {model_name}")
                return

            config_profile_key_to_edit = None
            profile_keys = list(model_configs_all_profiles.keys())

            if not profile_keys:
                tkinter.messagebox.showinfo("Info", f"Aucun profil de configuration trouvé pour {model_name}", parent=self)
                return

            if len(profile_keys) == 1:
                config_profile_key_to_edit = profile_keys[0]
            else:
                choice_dialog = customtkinter.CTkToplevel(self)
                choice_dialog.grab_set()
                choice_dialog.title(f"Select Profile for {model_name}")
                choice_dialog.geometry("350x350") # Adjusted height
                
                label = customtkinter.CTkLabel(choice_dialog, text=f"Model '{model_name}' has multiple configuration profiles.\nSelect one to edit:")
                label.pack(pady=10)
                
                chosen_profile_var = customtkinter.StringVar(value=profile_keys[0])
                
                radio_frame = customtkinter.CTkScrollableFrame(choice_dialog, height=100) 
                radio_frame.pack(pady=5, padx=10, fill="x")

                for key in profile_keys:
                    rb = customtkinter.CTkRadioButton(radio_frame, text=key, variable=chosen_profile_var, value=key)
                    rb.pack(anchor="w", padx=10, pady=2)
                
                user_choice_for_profile = None 

                def on_ok_profile():
                    nonlocal user_choice_for_profile
                    user_choice_for_profile = chosen_profile_var.get()
                    choice_dialog.destroy()

                def on_cancel_profile():
                    nonlocal user_choice_for_profile
                    user_choice_for_profile = None 
                    choice_dialog.destroy()

                button_frame_profile = customtkinter.CTkFrame(choice_dialog, fg_color="transparent")
                button_frame_profile.pack(pady=10, fill="x", expand=True)

                ok_button = customtkinter.CTkButton(button_frame_profile, text="OK", command=on_ok_profile)
                ok_button.pack(side="left", padx=20, pady=10, expand=True)
                cancel_button = customtkinter.CTkButton(button_frame_profile, text="Cancel", command=on_cancel_profile, fg_color="gray")
                cancel_button.pack(side="right", padx=20, pady=10, expand=True)
                
                self.wait_window(choice_dialog) 
                config_profile_key_to_edit = user_choice_for_profile
            
            if not config_profile_key_to_edit: 
                self.status_label.configure(text="Configuration profile selection cancelled.")
                return

            self.status_label.configure(text=f"Configuring {model_name} (profile: {config_profile_key_to_edit})...")
            self.update_idletasks()
            
            dialog = HyperparameterConfigDialog(self, model_name, self.memory, config_profile_key_to_edit)
            self.wait_window(dialog) 
            
            if hasattr(dialog, 'result') and dialog.result:
                action_taken = dialog.result.get("action")
                returned_data = dialog.result.get("data")
                if not returned_data:
                    self.status_label.configure(text=f"Configuration for {model_name} cancelled or error in returned data.")
                    return
                
                profile_key = returned_data.get("config_profile_key") if returned_data else "N/A"

                all_profiles_for_model_type_after_edit = returned_data.get("params_dict")

                if not profile_key or not all_profiles_for_model_type_after_edit:
                    self.status_label.configure(text=f"Configuration for {model_name} incomplete (missing profile key or params).")
                    return

                self.status_label.configure(text=f"Config for {model_name} (profile {profile_key}) action: {action_taken}")
                print(f"Dialog result for {model_name}: {dialog.result}")
                
                if action_taken == "save_and_run":
                    print(f"Run logic for {model_name} with new config from profile {profile_key} would be triggered here.")
                    # Example: self.run_specific_model_with_config(model_name, returned_data['params_dict'][profile_key])
                    model_ui_name_for_backend = self.models_config[model_name]["name"]
                    config_to_run_with = all_profiles_for_model_type_after_edit.get(profile_key)

                    if config_to_run_with is None:
                        tkinter.messagebox.showerror("Error", f"Could not find the configuration for profile '{profile_key}' of model '{model_name}'. Cannot run.", parent=self)
                        self.status_label.configure(text=f"Error: Config for profile {profile_key } not found.")
                        return
                    
                    if hasattr(config_to_run_with, 'to_container'): # Check if it's an OmegaConf object
                        config_to_run_with = OmegaConf.to_container(config_to_run_with, resolve=True, structured_cfg_mode=SCMode.DICT_CONFIG)

                    print(f"--- Triggering RUN for: {model_ui_name_for_backend} ---")
                    print(f"Using configuration from edited profile: '{profile_key}'")

                    self.run_button.configure(state="disabled")
                    self.optimize_button.configure(state="disabled")
                    # self.config_button is handled by its own finally block
                    self.status_label.configure(text=f"Running {model_ui_name_for_backend} with new config (profile: {profile_key})...")
                    self.update_idletasks()

                    try:
                        # Call the backend method that uses clf_optimisation
                        df_metrics = self.backend.run_single_model_with_config(
                            model_ui_name=model_ui_name_for_backend,
                            specific_config_dict=config_to_run_with  
                        )

                        print(f"\n--- Results for single run of {model_ui_name_for_backend} (profile: {profile_key}) ---")
                        if df_metrics is not None and not df_metrics.empty:
                            if "error" in df_metrics.columns and not df_metrics["error"].dropna().empty:
                                error_msg = df_metrics["error"].dropna().iloc[0]
                                print(f"Error during run: {error_msg}")
                                self.status_label.configure(text=f"Error running {model_ui_name_for_backend}: {error_msg}")
                                tkinter.messagebox.showerror("Run Error", f"Error running {model_ui_name_for_backend}:\n{error_msg}", parent=self)
                            else:
                                print(df_metrics.to_string())
                                self.status_label.configure(text=f"Run of {model_ui_name_for_backend} (profile: {profile_key}) complete. Results in terminal.")
                        else:
                            print("No metrics returned from single model run.")
                            self.status_label.configure(text=f"Run of {model_ui_name_for_backend} (profile: {profile_key}) finished; no results.")
                        print("-----------------------------------------------------")

                    except Exception as e_run:
                        print(f"An error occurred when trying to run {model_ui_name_for_backend} with new config: {e_run}")
                        traceback.print_exc()
                        tkinter.messagebox.showerror("Execution Error", f"An error occurred during the run of {model_ui_name_for_backend}:\n{e_run}", parent=self)
                        self.status_label.configure(text=f"Error during run of {model_ui_name_for_backend}: {e_run}")
                    finally:
                        # --- Re-enable UI elements ---
                        self.run_button.configure(state="normal")
                        self.optimize_button.configure(state="normal")
                        # config_button is re-enabled by its own `finally` block in `configure_hyperparameters`

             
            else:
                self.status_label.configure(text=f"Configuration for {model_name} cancelled or no changes.")
                
        except Exception as e:
            print(f"Error opening/handling config dialog for {model_name}: {e}")
            traceback.print_exc()
            self.status_label.configure(text=f"Error configuring {model_name}.")


    def _open_model_selection_dialog(self, selected_keys):
        selection_dialog = None
        try:
            selection_dialog = customtkinter.CTkToplevel(self)
            selection_dialog.grab_set()
            selection_dialog.title("Choisir le Modèle à Configurer")
            selection_dialog.geometry("400x500")
            
            def on_selection_dialog_close():
                if selection_dialog and selection_dialog.winfo_exists():
                    selection_dialog.grab_release()
                    selection_dialog.destroy()
            
            selection_dialog.protocol("WM_DELETE_WINDOW", on_selection_dialog_close)
            
            label = customtkinter.CTkLabel(selection_dialog, text="Choisissez le modèle à configurer:")
            label.pack(pady=10)
            
            selected_model_var = customtkinter.StringVar() # Initialize without default
            
            radio_frame = customtkinter.CTkScrollableFrame(selection_dialog, height=150)
            radio_frame.pack(pady=5, padx=10, fill="x")

            configurable_models = []
            for model_name in selected_keys:
                if self.memory.get_model_params(model_name): # Check if any config exists
                    configurable_models.append(model_name)
                    radio = customtkinter.CTkRadioButton(
                        radio_frame,
                        text=model_name,
                        variable=selected_model_var,
                        value=model_name
                    )
                    radio.pack(anchor="w", padx=20, pady=5)
            
            if not configurable_models:
                tkinter.messagebox.showinfo("Info", "Aucun des modèles sélectionnés n'a de configuration personnalisable.", parent=self)
                on_selection_dialog_close()
                return
            
            selected_model_var.set(configurable_models[0]) # Set default after populating
            
            def configure_selected():
                try:
                    model_to_config = selected_model_var.get()
                    if model_to_config: # Ensure something is selected
                        on_selection_dialog_close() # Close this dialog first
                        self._open_single_model_config(model_to_config) # Then open the main config dialog
                except Exception as e:
                    print(f"Erreur lors de la sélection du modèle: {e}")
                    traceback.print_exc()
                    on_selection_dialog_close()
            
            button_frame = customtkinter.CTkFrame(selection_dialog, fg_color="transparent")
            button_frame.pack(pady=20, fill="x")
            
            ok_button = customtkinter.CTkButton(button_frame, text="Configurer", command=configure_selected)
            ok_button.pack(side="left", padx=10, expand=True)
            
            cancel_button = customtkinter.CTkButton(
                button_frame, 
                text="Annuler", 
                command=on_selection_dialog_close,
                fg_color="gray"
            )
            cancel_button.pack(side="right", padx=10, expand=True)
            
        except Exception as e:
            print(f"Erreur lors de l'ouverture de la dialog de sélection: {e}")
            traceback.print_exc()
            if selection_dialog and selection_dialog.winfo_exists():
                selection_dialog.grab_release()
                selection_dialog.destroy()


    def get_selected_models(self):
        return [model_key for model_key, var in self.checkbox_vars.items() if var.get()]

    def run_selected_models(self):
        selected_keys = self.get_selected_models() 
        if not selected_keys:
            tkinter.messagebox.showwarning("No Selection", "Please select at least one model.", parent=self)
            return

        print(f"--- Starting Initial Run for: {selected_keys} ---")
        self.run_button.configure(state="disabled", text="Running...")
        self.optimize_button.configure(state="disabled") 
        self.config_button.configure(state="disabled") 
        self.status_label.configure(text=f"Running initial models: {', '.join(selected_keys)}...")
        self.update_idletasks()  

        # Prepare model configurations to pass to backend
        configs_to_run = {}
        for model_name_key in selected_keys: # model_name_key is like "CNN", "MLP"
            # Get all profiles for this model type
            all_profiles_for_model = self.memory.get_model_params(model_name_key)
            if all_profiles_for_model:
 
                first_profile_key = list(all_profiles_for_model.keys())[0]
                config_for_first_profile = all_profiles_for_model[first_profile_key]
                
                
                # The model_ui_name is what's shown in checkboxes,  
                model_ui_name = self.models_config[model_name_key]["name"]
                
                # We need to pass the actual configuration dictionary.
                # If it's OmegaConf, convert it.
                if isinstance(config_for_first_profile, (DictConfig, ListConfig)):
                    configs_to_run[model_ui_name] = OmegaConf.to_container(config_for_first_profile, resolve=True, structured_cfg_mode=SCMode.DICT_CONFIG)
                else:
                    configs_to_run[model_ui_name] = config_for_first_profile
                
                print(f"\nConfiguration for initial run of {model_ui_name} (from profile {first_profile_key}):")
                pprint(configs_to_run[model_ui_name])
            else:
                print(f"No configuration found for {model_name_key}, will run with backend defaults if any.")
                configs_to_run[model_name_key] = None  

        try:
            # Backend expects list of UI names and a dict of their configs
            ui_names_to_run = [self.models_config[key]["name"] for key in selected_keys]
            df_metrics = self.backend.run_selected_model(ui_names_to_run, configs_to_run)

            print("\n=============== Backend Initial Run Results ================")
            if df_metrics is not None and not df_metrics.empty:
                print(df_metrics.to_string())
                self.status_label.configure(text="Initial run complete. Results printed to terminal.")
            else:
                print("Backend did not return results for initial run.")
                self.status_label.configure(text="Initial run finished, but no results were returned.")
            print("==========================================================")

        except Exception as e:
            print(f"An error occurred during initial model execution: {e}")
            traceback.print_exc()
            tkinter.messagebox.showerror("Execution Error", f"An error occurred during initial run:\n{e}", parent=self)
            self.status_label.configure(text=f"Error during initial run: {e}")
        finally:
            self.run_button.configure(state="normal", text="Run Selected (Initial)")
            self.optimize_button.configure(state="normal") 
            self.config_button.configure(state="normal")  
 
    def _estimate_computation_time(self, model_name, n_trials, xapp, yapp, epochs):
        
            time_per_trial_estimate = self.backend.estimate_single_trial_time(model_name, xapp, yapp, epochs)
            print("epochs", epochs)
            total_estimated_time_sec = n_trials * time_per_trial_estimate * (epochs/2)
            total_estimated_time_min = total_estimated_time_sec / 60
            total_estimated_time_hr = total_estimated_time_min / 60
            print("\n--- Résumé de l'estimation ---")
            print(f"Nombre d'essais à exécuter : {n_trials}")
            print(f"Temps estimé par essai (benchmark) : {time_per_trial_estimate:.2f} secondes")
            print(f"TEMPS TOTAL ESTIMÉ : {total_estimated_time_sec:.2f} secondes (~{total_estimated_time_min:.2f} minutes ou ~{total_estimated_time_hr:.2f} heures)")
            print("Note: Le temps réel peut être plus court grâce à l'EarlyStopping.")
            print("==============================================\n")

            message = (
                "\n--- Résumé de l'estimation ---\n"
                f"Nombre d'essais à exécuter : {n_trials}\n"
                f"Temps estimé par essai (benchmark) : {time_per_trial_estimate:.2f} secondes\n"
                f"TEMPS TOTAL ESTIMÉ : {total_estimated_time_sec:.2f} secondes "
                f"(~{total_estimated_time_min:.2f} minutes ou ~{total_estimated_time_hr:.2f} heures)\n"
                f"Note: Le temps réel peut être plus court grâce à l'EarlyStopping.\n"
                f"Selectionnez OK si vous souhaitez continuer avec l'optimisation.\n"

                "==============================================\n"
            )
            return  message
    
    def _get_optimizer_choice_dialog(self):
            xapp = self.datasets_register["xdata_app"][:]
            yapp = self.datasets_register["ydata_app"][:]
            dialog = customtkinter.CTkToplevel(self) 
            dialog.grab_set() 
            dialog.title("Select Optimizer")
            dialog.geometry("550x550")
            label = customtkinter.CTkLabel(dialog, text="Choose an optimization algorithm:")
            label.pack(pady=10)

            dialog_result = None 

            optimizer_mapping = {
                "Hyperband": "hyperbandOptimizer",
                "Bayesian Optimization": "bayesianOptimizer",
                "Random Search": "randomOptimizer",
                "Grid Search": "gridOptimizer"
            }
            optimizer_display_names = list(optimizer_mapping.keys())
            selected_optimizer_str = customtkinter.StringVar(value=optimizer_display_names[0])
            option_menu = customtkinter.CTkOptionMenu(dialog, variable=selected_optimizer_str, values=optimizer_display_names)
            option_menu.pack(pady=10, padx=20, fill="x")

            label_params = customtkinter.CTkLabel(dialog, text="2. Set optimization parameters:", font=customtkinter.CTkFont(weight="bold"))
            label_params.pack(pady=(20, 5), padx=20, anchor="w")

            input_frame = customtkinter.CTkFrame(dialog, fg_color="transparent")
            input_frame.pack(pady=5, padx=20, fill="x")
            input_frame.grid_columnconfigure(1, weight=1)

            # Champ pour N_TRIALS
            n_trials_label = customtkinter.CTkLabel(input_frame, text="Number of Trials:")
            n_trials_label.grid(row=0, column=0, padx=(0, 10), pady=5, sticky="w")
            trials_var = customtkinter.StringVar(value=str(getattr(self, 'n_trials', 50)))
            n_trials_entry = customtkinter.CTkEntry(input_frame, textvariable=trials_var)
            n_trials_entry.grid(row=0, column=1, pady=5, sticky="ew")

            # Champ pour EPOCHS
            epochs_label = customtkinter.CTkLabel(input_frame, text="Number of Epochs:")
            epochs_label.grid(row=1, column=0, padx=(0, 10), pady=5, sticky="w")
            epochs_var = customtkinter.StringVar(value=str(getattr(self, 'epochs', 10)))
            epochs_entry = customtkinter.CTkEntry(input_frame, textvariable=epochs_var)
            epochs_entry.grid(row=1, column=1, pady=5, sticky="ew")

            time_estimate_label = customtkinter.CTkLabel(dialog, text="Cliquez sur 'Estimate Time' pour une prédiction.", text_color="gray")
            time_estimate_label.pack(pady=5, padx=20)

            debounce_timer = None
            def update_estimate_dynamically(*args):
                try:
                    n_trials = int(trials_var.get())
                    epochs = int(epochs_var.get())
                    model_name = self.get_selected_models()[0] if self.get_selected_models() else None
                    
                    if not model_name:
                        time_estimate_label.configure(text="Please select a model in the main window first.")
                        return

                    estimate_summary = self._estimate_computation_time(
                        model_name=model_name, n_trials=n_trials, xapp=xapp, yapp=yapp, epochs=epochs
                    )
                    time_estimate_label.configure(text=estimate_summary)
                except (ValueError, TypeError):
                    time_estimate_label.configure(text="Please enter valid positive numbers for trials and epochs.")
                except Exception as e:
                    time_estimate_label.configure(text=f"Error during estimation: {e}")

            def debounced_update(*args):
                nonlocal debounce_timer
                if debounce_timer:
                    dialog.after_cancel(debounce_timer)
                debounce_timer = dialog.after(400, update_estimate_dynamically)

            trials_var.trace_add("write", debounced_update)
            epochs_var.trace_add("write", debounced_update)

            chosen_optimizer_method = None 
            def on_ok():
                    nonlocal dialog_result
                    try:
                        n_trials = int(trials_var.get())
                        epochs = int(epochs_var.get())
                        if n_trials <= 0 or epochs <= 0:
                            raise ValueError("Values must be positive.")
                        
                        dialog_result = {
                            "optimizer": optimizer_mapping[selected_optimizer_str.get()],
                            "n_trials": n_trials,
                            "epochs": epochs
                        }
                        dialog.destroy()
                    except ValueError as e:
                        tkinter.messagebox.showerror("Invalid Input", f"Please enter valid positive numbers for trials and epochs.\nError: {e}", parent=dialog)

            def on_cancel():
                    nonlocal dialog_result
                    dialog_result = None
                    dialog.destroy()

            def on_estimate():
                model_name = self.get_selected_models()[0] if self.get_selected_models() else None
                n_trials = self.n_trials 
                epochs = self.epochs   

                estimate_summary = self._estimate_computation_time(
                model_name=model_name,
                n_trials=n_trials,
                xapp= xapp,
                yapp= yapp,
                epochs=epochs
            )

                time_estimate_label.configure(text=estimate_summary)
            
            button_frame = customtkinter.CTkFrame(dialog, fg_color="transparent")
            button_frame.pack(pady=10, fill="x")
            ok_button = customtkinter.CTkButton(button_frame, text="OK", command=on_ok)
            ok_button.pack(side="left", padx=10, expand=True)
            dialog.bind("<Return>", lambda event: on_ok()) 
            # estimate_button = customtkinter.CTkButton(button_frame, text="Estimate Time", command=on_estimate, fg_color="gray")
            # estimate_button.pack(side="left", padx=5, expand=True)
            cancel_button = customtkinter.CTkButton(button_frame, text="Cancel", command=on_cancel, fg_color="gray")
            cancel_button.pack(side="right", padx=10, expand=True)
              
            
                

            dialog.bind("<Escape>", lambda event: on_cancel())

            debounced_update()
            self.wait_window(dialog) 
            return dialog_result

    def optimize_selected_models(self):
        selected_keys = self.get_selected_models()  
        if not selected_keys:
            tkinter.messagebox.showwarning("No Selection", "Please select at least one model to optimize.", parent=self)
            return
        if not self.backend or not self.memory:
             tkinter.messagebox.showerror("Backend/Memory Error", "Backend or Memory not initialized. Cannot optimize.", parent=self)
             return
        

        optimization_config = self._get_optimizer_choice_dialog()
            
        if not optimization_config:
                print("Optimizer selection and configuration cancelled.")
                self.status_label.configure(text="Optimization cancelled.")
                return

            # Extraire les paramètres du dictionnaire retourné
        chosen_optimizer_method_name = optimization_config["optimizer"]
        n_trials = optimization_config["n_trials"]
        epochs = optimization_config["epochs"]
        
        # Sauvegarder les valeurs
        self.n_trials = n_trials
        self.epochs = epochs

        print(f"\n--- Starting Optimization Process for: {selected_keys} ({n_trials} trials each) ---")
        self.run_button.configure(state="disabled")  
        self.optimize_button.configure(state="disabled", text="Optimizing...")
        self.config_button.configure(state="disabled")
        self.status_label.configure(text=f"Starting optimization for {len(selected_keys)} model(s)...")
        self.update_idletasks()
 
        # Keys in memory_map should match keys from self._get_models_config()
        memory_map = {
            "MLP": "mlp_params", "CNN": "cnn_params", "RNN": "rnn_params",
            "LSTM": "lstm_params", "Autoencoder": "autoencoder_params",
            "TabNet": "tabnet_params","TabTransformer": "tabtransformer_params",  
            "FTTransformer": "fttransformer_params","Saint": "saint_params",  
            "TabPFN": None, "Wide and Deep": "wideanddeep_params", 
            "DANet": "danet_params","AutoInt": "autoint_params",  
            "Node Classifier": "nodeclassifier_params",  
            "GATE": "gate_params","Category Embedding": "categoryembedding_params", 
            "GANDALF": "gandalf_params","transformer": "transformer_keras_params",  
            "gradientboosting": "gradientboosting_params",  
        }

        all_optimizations_successful = True
        for model_key_from_checkbox in selected_keys:
            model_ui_name = self.models_config[model_key_from_checkbox]["name"]  
            print(f"\n--- Optimizing: {model_ui_name} ---")
            self.status_label.configure(text=f"Optimizing {model_ui_name} ({n_trials} trials)...")
            self.update_idletasks()

            memory_attr_name = memory_map.get(model_key_from_checkbox)

            if memory_attr_name is None:
                 if model_key_from_checkbox in memory_map: 
                      print(f"Model '{model_ui_name}' mapped to None in memory_map. Assuming no base config needed or handled differently by backend.")
                      tkinter.messagebox.showinfo("Skipping Optimization", f"Optimization logic for '{model_ui_name}' might not require specific base parameters or is not fully implemented yet. Skipping.", parent=self)
                      continue
                 else:
                      print(f"Error: No memory parameter attribute defined in memory_map for '{model_key_from_checkbox}'. Cannot get base config.")
                      tkinter.messagebox.showerror("Config Error", f"Memory mapping missing for '{model_ui_name}'. Cannot optimize.", parent=self)
                      all_optimizations_successful = False
                      continue
            try:
                params_for_model_type_all_profiles = getattr(self.memory, memory_attr_name) 
                if not isinstance(params_for_model_type_all_profiles, dict) or not params_for_model_type_all_profiles:
                     raise ValueError(f"Memory attribute '{memory_attr_name}' is not a non-empty dictionary.")
            except AttributeError:
                 print(f"Error: Memory object does not have attribute '{memory_attr_name}'.")
                 tkinter.messagebox.showerror("Memory Error", f"Attribute '{memory_attr_name}' not found in Memory class for {model_ui_name}.", parent=self)
                 all_optimizations_successful = False
                 continue
            except ValueError as ve:
                 print(f"Error: {ve}")
                 tkinter.messagebox.showerror("Memory Error", f"Invalid parameters found for {model_ui_name} in Memory.{memory_attr_name}.", parent=self)
                 all_optimizations_successful = False
                 continue
            
            try:
                # For optimization, we usually use the *first available profile* as the base
                first_profile_key = next(iter(params_for_model_type_all_profiles)) 
                base_config_dict_for_opt = params_for_model_type_all_profiles[first_profile_key]
                
                # Ensure it's a Python dict for the backend
                if isinstance(base_config_dict_for_opt, (DictConfig, ListConfig)):
                    base_config_dict_for_opt = OmegaConf.to_container(base_config_dict_for_opt, resolve=True, structured_cfg_mode=SCMode.DICT_CONFIG)
                else:
                    base_config_dict_for_opt = copy.deepcopy(base_config_dict_for_opt) # Ensure it's a mutable copy

                # base_config_dict_for_opt['config_key_original_profile'] = first_profile_key # Optional: for logging
                print(f"Using base configuration for optimization from profile: '{first_profile_key}' for model {model_ui_name}")
            except StopIteration: 
                 print(f"Error: Parameter dictionary 'self.memory.{memory_attr_name}' is empty. Cannot find a base configuration.")
                 tkinter.messagebox.showerror("Config Error", f"No configurations found for {model_ui_name} in Memory.{memory_attr_name}.", parent=self)
                 all_optimizations_successful = False
                 continue
            except Exception as e:
                 print(f"Error getting base configuration for {model_ui_name}: {e}")
                 traceback.print_exc()
                 all_optimizations_successful = False
                 continue
            
            self.status_label.configure(text=f"Select HPs to optimize for {model_ui_name}...")
            selection_dialog = HyperparameterSelectionDialog(self, model_ui_name, base_config_dict_for_opt)
            keys_to_optimize = selection_dialog.get_selection()

            if keys_to_optimize is None:
                print(f"Optimization for {model_ui_name} cancelled by user during hyperparameter selection.")
                self.status_label.configure(text=f"Optimization for {model_ui_name} cancelled.")
                continue # Passe au modèle suivant

            if not keys_to_optimize:
                tkinter.messagebox.showinfo("No Selection", f"You did not select any hyperparameters to optimize for {model_ui_name}. Skipping this model.", parent=self)
                continue
            
            try:
                optimizer_func = getattr(self.backend, chosen_optimizer_method_name)
                print(f"Calling {chosen_optimizer_method_name} for {model_ui_name} with n_trials={n_trials} and base_config from profile '{first_profile_key}'")
                
                 
                optimization_summary, tuner_object = optimizer_func(
                    model_name=model_ui_name,  
                    
                    max_epochs= epochs,    
                    n_trials=n_trials
                )
                
                if optimization_summary:
                    print(f"--- Optimization for {model_ui_name} Finished ---")
                    if 'error' in optimization_summary:
                        print(f"  Optimization Error: {optimization_summary['error']}")
                        tkinter.messagebox.showwarning("Optimization Issue", f"Optimization for {model_ui_name} encountered an issue: {optimization_summary['error']}", parent=self)
                        all_optimizations_successful = False 
                    print("  Optimization Summary:")
                    for key, value in optimization_summary.items():
                        if key == 'best_hyperparameters':
                            print(f"    {key}:")
                            if isinstance(value, dict) and value:
                                for hp_key, hp_val in value.items(): print(f"      - {hp_key}: {hp_val}")
                            else: print(f"      (No best hyperparameters found or error in retrieval)")
                        elif key == 'test_set_results':
                            print(f"    {key}:")
                            if isinstance(value, dict) and value:
                                for test_key, test_val in value.items(): print(f"      - {test_key}: {test_val:.4f}" if isinstance(test_val, float) else f"      - {test_key}: {test_val}")
                            else: print(f"      ({value if value else 'No test results or not evaluated'})")
                        elif key != 'error': print(f"    {key}: {value}")

                    if tuner_object and isinstance(tuner_object, kt.Tuner):
                        print("\n  Keras Tuner Info:")
                        print(f"    Project Name: {tuner_object.project_name}, Directory: {tuner_object.directory}")
                        try:
                            all_trials = tuner_object.oracle.get_best_trials(num_trials=tuner_object.oracle.max_trials)
                            print(f"    Total trials performed: {len(all_trials)}")
                            if all_trials:
                                best_trial_overall = all_trials[0] 
                                objective_name = tuner_object.oracle.objective.name if hasattr(tuner_object.oracle, 'objective') and tuner_object.oracle.objective else "Score"
                                print(f"    Best Trial ID: {best_trial_overall.trial_id}, Score ({objective_name}): {best_trial_overall.score:.5f}")
                                print(f"    Best Trial Hyperparameters: {best_trial_overall.hyperparameters.values}")
                            else: print("    No trials completed successfully to display summary.")
                        except Exception as e_tuner_info: print(f"    Error retrieving detailed tuner info: {e_tuner_info}")
                    elif tuner_object: print("\n  Note: A tuner-related object was returned, but it's not a Keras Tuner instance.")
                    else: print("\n  No Keras Tuner object returned for detailed info.")
                else:
                     print(f"--- Optimization for {model_ui_name} may have failed (no summary returned) ---")
                     tkinter.messagebox.showwarning("Optimization Issue", f"Optimization process for {model_ui_name} finished but might have encountered issues (no summary). Check terminal.", parent=self)
                     all_optimizations_successful = False
            except Exception as e:
                print(f"An error occurred during optimization for {model_ui_name}: {e}")
                traceback.print_exc()
                tkinter.messagebox.showerror("Optimization Runtime Error", f"An error occurred during {model_ui_name} optimization:\n{e}", parent=self)
                all_optimizations_successful = False
               
        print("\n--- Optimization Process Finished ---")
        if all_optimizations_successful:
             self.status_label.configure(text="Optimization process finished for all selected models. Check terminal for results.")
        else:
             self.status_label.configure(text="Optimization process finished, but some models encountered errors. Check terminal.")
        self.run_button.configure(state="normal") 
        self.optimize_button.configure(state="normal", text="Optimize Selected")
        self.config_button.configure(state="normal")


if __name__ == "__main__":
    customtkinter.set_appearance_mode("dark")
    customtkinter.set_default_color_theme("dark-blue")
    app = ModelSelectionApp()
    app.mainloop()