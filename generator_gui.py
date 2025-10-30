import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression, make_classification, make_blobs, make_moons, make_circles, load_digits, load_iris, load_breast_cancer, load_diabetes, load_wine, fetch_california_housing
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

from mpl_toolkits.mplot3d import Axes3D
import math
import sympy
from sympy.parsing.sympy_parser import parse_expr
from sympy import lambdify, symbols
from sklearn.decomposition import PCA

class Tooltip:
    """
    Creates a tooltip for a given widget.
    """
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip_window = None
        self.widget.bind("<Enter>", self.enter)
        self.widget.bind("<Leave>", self.leave)
        self.id = None

    def enter(self, event=None):
        self.id = self.widget.after(500, self.show_tooltip)

    def leave(self, event=None):
        if self.id:
            self.widget.after_cancel(self.id)
            self.id = None
        if self.tooltip_window:
            self.tooltip_window.destroy()
            self.tooltip_window = None

    def show_tooltip(self):
        x, y, _, _ = self.widget.bbox("insert")
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 25

        self.tooltip_window = tk.Toplevel(self.widget)
        self.tooltip_window.wm_overrideredirect(True)
        self.tooltip_window.wm_geometry(f"+{x}+{y}")

        label = tk.Label(self.tooltip_window, text=self.text, justify='left',
                         background="#ffffe0", relief='solid', borderwidth=1,
                         wraplength=200) # Wraplength prevents the tooltip from being too wide
        label.pack(ipadx=1)

class DatasetGeneratorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("综合数据集生成器")
        self.root.geometry("1000x700")

        # --- Data Storage ---
        self.X = None
        self.y = None

        # --- UI Layout ---
        control_frame = ttk.Frame(root, padding="10")
        control_frame.pack(side="left", fill="y")

        self.plot_frame = ttk.Frame(root, padding="10")
        self.plot_frame.pack(side="right", fill="both", expand=True)

        # --- Matplotlib Figure ---
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # --- Control Widgets ---
        # 1. Problem Type
        ttk.Label(control_frame, text="1. 选择问题类型", font=("Helvetica", 12, "bold")).pack(fill='x', pady=5)
        self.problem_type = tk.StringVar(value="classification")
        
        problem_type_frame = ttk.Frame(control_frame)
        problem_type_frame.pack(fill='x')
        ttk.Radiobutton(problem_type_frame, text="分类", variable=self.problem_type, value="classification", command=self.update_ui).pack(side='left', anchor='w')
        ttk.Radiobutton(problem_type_frame, text="回归", variable=self.problem_type, value="regression", command=self.update_ui).pack(side='left', anchor='w', padx=10)
        self.add_tooltip(problem_type_frame, "选择分类或回归任务。\n这将改变下方可用的特定参数。")
        self.problem_type.trace("w", self.update_ui)

        # --- Parameter Frames ---
        self.common_params_frame = ttk.Frame(control_frame)
        self.class_frame = ttk.Frame(control_frame)
        self.reg_frame = ttk.Frame(control_frame)

        # 2. Common Parameters
        ttk.Separator(self.common_params_frame).pack(fill='x', pady=10)
        ttk.Label(self.common_params_frame, text="2. 通用参数", font=("Helvetica", 12, "bold")).pack(fill='x', pady=5)
        self.n_samples_var, self.n_samples_entry = self.create_parameter_entry(self.common_params_frame, "样本数量:", 200, "推荐: 10-2000", tooltip_text="生成的数据点的总数。")
        self.n_features_var, self.n_features_entry = self.create_parameter_entry(self.common_params_frame, "特征维度:", 2, "推荐: 1-10", tooltip_text="每个数据点的特征数量。\n对于'Moons'和'Circles'，此值固定为2。")
        
        # --- Noise Controls ---
        noise_frame = ttk.Frame(self.common_params_frame)
        noise_frame.pack(fill='x', pady=2)
        ttk.Label(noise_frame, text="噪声模式:", width=12).pack(side='left')
        self.noise_mode_var = self.create_combobox(noise_frame, "", ["标签翻转", "全局离群点", "边界高斯模糊"], tooltip_text="标签翻转: (分类)随机改变标签。(回归)为目标值添加高斯噪声。\n全局离群点: 在整个特征空间中随机生成离群点。\n边界高斯模糊: 对样本坐标施加高斯扰动以模糊边界。")
        self.noise_level_var, self.noise_level_entry = self.create_parameter_entry(noise_frame, "噪声水平:", 0.1, "0.0-1.0", tooltip_text="噪声的强度。\n具体含义取决于噪声模式(如翻转比例、离群点比例、高斯噪声标准差等)。")
        
        # --- Dimensionality Reduction Controls (initially hidden) ---
        self.dr_frame = ttk.Frame(self.common_params_frame)
        dr_label_frame = ttk.Frame(self.dr_frame)
        dr_label_frame.pack(fill='x')
        ttk.Label(dr_label_frame, text="高维可视化:", width=12).pack(side='left')
        self.add_tooltip(dr_label_frame, "当特征维度大于3时，使用PCA将数据降维至2D或3D进行可视化。")
        
        dr_radio_frame = ttk.Frame(self.dr_frame)
        dr_radio_frame.pack(fill='x')
        self.dr_target_dim_var = tk.StringVar(value="2")
        ttk.Radiobutton(dr_radio_frame, text="降至2D", variable=self.dr_target_dim_var, value="2").pack(side='left')
        ttk.Radiobutton(dr_radio_frame, text="降至3D", variable=self.dr_target_dim_var, value="3").pack(side='left')
        self.n_features_var.trace("w", self.toggle_dr_controls)
        
        # 3. Classification Parameters
        ttk.Separator(self.class_frame).pack(fill='x', pady=10)
        ttk.Label(self.class_frame, text="3. 分类特定参数", font=("Helvetica", 12, "bold")).pack(fill='x', pady=5)
        self.class_shape = self.create_combobox(self.class_frame, "数据形状:", ["Blobs", "Moons", "Circles", "自定义", "从Sklearn加载..."], tooltip_text="选择生成数据集的基本形状或模式。")
        self.class_shape.trace("w", self.on_class_shape_change)
        
        # Sklearn loader for classification
        self.sklearn_class_frame = ttk.Frame(self.class_frame)
        
        # Explicitly define the list to ensure it's clean
        classification_datasets = sorted(list(set(["Digits", "Iris", "Breast Cancer", "Wine"])))
        self.sklearn_class_loader = self.create_combobox(self.sklearn_class_frame, "数据集:", classification_datasets, tooltip_text="从Scikit-learn库加载一个经典的分类数据集。")
        
        self.custom_class_frame = ttk.Frame(self.class_frame)
        
        # --- Mode Selection ---
        mode_frame = ttk.Frame(self.custom_class_frame)
        mode_frame.pack(fill='x', pady=(0, 5))
        ttk.Label(mode_frame, text="定义模式:").pack(side='left')
        self.custom_class_mode = tk.StringVar(value="region")
        ttk.Radiobutton(mode_frame, text="区域", variable=self.custom_class_mode, value="region").pack(side='left', padx=5)
        ttk.Radiobutton(mode_frame, text="边界", variable=self.custom_class_mode, value="boundary").pack(side='left', padx=5)
        self.add_tooltip(mode_frame, "区域: 使用不等式定义每个类别的封闭区域。\n边界: 使用等式定义不同类别之间的分界线。")
        self.custom_class_mode.trace("w", self.update_custom_class_labels)
        
        self.include_background_var = tk.BooleanVar(value=False)
        self.background_checkbox = ttk.Checkbutton(mode_frame, text="包含背景类", variable=self.include_background_var)
        self.background_checkbox.pack(side='left', padx=10)

        # --- Formula Input ---
        self.formula_input_frame = ttk.Frame(self.custom_class_frame)
        self.formula_input_frame.pack(fill='x')
        self.custom_class_label = ttk.Label(self.formula_input_frame, text="区域 (不等式, 每行一类):")
        self.custom_class_label.pack(side='left', anchor='n', padx=(5,0))
        self.add_tooltip(self.formula_input_frame, "输入Sympy/Python语法的公式。\n区域模式: 每行一个不等式代表一类, e.g., x_1**2 + x_2**2 < 4\n边界模式: 每行一个等式代表一个边界, e.g., x_1 = x_2**2")
        self.custom_class_text = tk.Text(self.formula_input_frame, height=5, width=30)
        self.custom_class_text.insert("1.0", "(x_1**2 + x_2**2 < 9) & (x_1**2 + x_2**2 > 4)\nx_1 > 2.5")
        self.custom_class_text.pack(side='left', fill='x', expand=True, padx=5)

        # --- Domain Shape for Custom Class ---
        self.class_domain_frame, self.class_domain_var, self.class_min_var, self.class_max_var = self.create_domain_controls(self.custom_class_frame, tooltip_text="为'自定义'模式下的数据点指定生成空间的形状和范围。")
        self.class_domain_frame.pack(fill='x', pady=2)

        self.n_classes_var, self.n_classes_entry = self.create_parameter_entry(self.class_frame, "类别数量:", 3, "推荐: 2-8", tooltip_text="生成团簇(Blob)的数量。")
        self.class_sep_var, self.class_sep_entry = self.create_parameter_entry(self.class_frame, "类别间距:", 1.0, "推荐: 0.1-5.0", tooltip_text="团簇(Blob)的间距。值越大，类别越分明。")

        # 4. Regression Parameters
        ttk.Separator(self.reg_frame).pack(fill='x', pady=10)
        ttk.Label(self.reg_frame, text="3. 回归特定参数", font=("Helvetica", 12, "bold")).pack(fill='x', pady=5)
        self.reg_func = self.create_combobox(self.reg_frame, "目标函数:", ["线性", "二次方", "正弦", "自定义", "从Sklearn加载..."], tooltip_text="选择生成回归数据的目标函数或模式。")
        
        # Sklearn loader for regression
        self.sklearn_reg_frame = ttk.Frame(self.reg_frame)
        
        # Explicitly define the list to ensure it's clean
        regression_datasets = sorted(["California Housing", "Diabetes"])
        self.sklearn_reg_loader = self.create_combobox(self.sklearn_reg_frame, "数据集:", regression_datasets, tooltip_text="从Scikit-learn库加载一个经典的回归数据集。")
        self.reg_func.trace("w", lambda *args: self.toggle_sklearn_loader('regression'))
        
        self.custom_func_frame = ttk.Frame(self.reg_frame)

        # --- Domain Shape for Custom Reg ---
        self.reg_domain_frame, self.reg_domain_var, self.reg_min_var, self.reg_max_var = self.create_domain_controls(self.custom_func_frame, tooltip_text="为'自定义'模式下的数据点指定生成空间的形状和范围。")
        self.reg_domain_frame.pack(fill='x', pady=2)

        # --- Output Clipping ---
        self.output_clip_frame = ttk.Frame(self.custom_func_frame)
        self.output_mode_var = self.create_combobox(self.output_clip_frame, "输出范围:", ["无限制", "裁剪", "拒绝采样"], tooltip_text="限制自定义回归函数输出值的范围。\n无限制: 不作处理。\n裁剪: 超出范围的值被设为上/下限。\n拒绝采样: 重新生成点直到其输出值在范围内。")
        self.output_min_var = tk.DoubleVar(value=-10.0)
        self.output_max_var = tk.DoubleVar(value=10.0)
        entry_min = ttk.Entry(self.output_clip_frame, textvariable=self.output_min_var, width=6)
        entry_min.pack(side='left', padx=(0,2))
        ttk.Label(self.output_clip_frame, text="至").pack(side='left', padx=2)
        entry_max = ttk.Entry(self.output_clip_frame, textvariable=self.output_max_var, width=6)
        entry_max.pack(side='left')
        
        def toggle_entries(*args):
            state = 'normal' if self.output_mode_var.get() != "无限制" else 'disabled'
            entry_min.config(state=state)
            entry_max.config(state=state)
        
        self.output_mode_var.trace("w", toggle_entries)
        toggle_entries() # Set initial state
        self.output_clip_frame.pack(fill='x', pady=2)

        custom_func_formula_frame = ttk.Frame(self.custom_func_frame)
        custom_func_formula_frame.pack(fill='x', pady=2)
        ttk.Label(custom_func_formula_frame, text="公式 f(x_1, ...):").pack(side='left', padx=(5,0))
        self.add_tooltip(custom_func_formula_frame, "输入一个Sympy/Python语法的公式来定义回归函数, e.g., 2*x_1 + sin(x_2)")
        self.latex_var = tk.StringVar(value="x_1**2 + sin(x_2)")
        ttk.Entry(custom_func_formula_frame, textvariable=self.latex_var, width=30).pack(side='left', fill='x', expand=True, padx=5)

        self.reg_func.trace("w", self.toggle_custom_func)

        # 6. Actions
        ttk.Separator(control_frame).pack(fill='x', pady=10)
        ttk.Label(control_frame, text="4. 操作", font=("Helvetica", 12, "bold")).pack(fill='x', pady=5)
        
        self.btn_generate = ttk.Button(control_frame, text="生成并绘图", command=self.generate_and_plot)
        self.btn_generate.pack(fill='x', pady=5)
        
        save_frame = ttk.Frame(control_frame)
        save_frame.pack(fill='x', pady=5)
        self.filename_var = tk.StringVar(value="generated_dataset.csv")
        ttk.Entry(save_frame, textvariable=self.filename_var).pack(side='left', fill='x', expand=True)
        ttk.Button(save_frame, text="保存", command=self.save_data).pack(side='left', padx=5)

        # Initial UI state
        self.update_ui()
        self.toggle_custom_func()
        self.on_class_shape_change() # Set initial state for classification UI

    def add_tooltip(self, widget, text):
        # Attach to the frame, but show tooltip for all children
        Tooltip(widget, text)
        for child in widget.winfo_children():
            Tooltip(child, text)

    def on_class_shape_change(self, *args):
        self.toggle_feature_slider()
        self.toggle_sklearn_loader('classification')

    def create_range_controls(self, parent):
        range_frame = ttk.Frame(parent)
        ttk.Label(range_frame, text="数值范围:").pack(side='left', padx=(5,0))
        min_var = tk.DoubleVar(value=-10.0)
        max_var = tk.DoubleVar(value=10.0)
        ttk.Entry(range_frame, textvariable=min_var, width=6).pack(side='left')
        ttk.Label(range_frame, text="至").pack(side='left', padx=2)
        ttk.Entry(range_frame, textvariable=max_var, width=6).pack(side='left')
        return range_frame, min_var, max_var

    def create_parameter_entry(self, parent, text, default_val, recommended_range, tooltip_text=None):
        frame = ttk.Frame(parent)
        frame.pack(fill='x', pady=2)
        if text:
            ttk.Label(frame, text=text, width=12).pack(side='left')
            var = tk.StringVar(value=str(default_val))
            entry = ttk.Entry(frame, textvariable=var, width=8)
            entry.pack(side='left', padx=5)
            ttk.Label(frame, text=f"({recommended_range})").pack(side='left', anchor='w', fill='x', expand=True)
            if tooltip_text:
                help_label = ttk.Label(frame, text=" (?)", cursor="question_arrow")
                help_label.pack(side='right')
                Tooltip(help_label, tooltip_text)
            
        entry.container = frame # Attach frame for hiding/showing
        return var, entry

    def toggle_dr_controls(self, *args):
        try:
            features = int(self.n_features_var.get())
            if features > 3:
                self.dr_frame.pack(fill='x', pady=2)
            else:
                self.dr_frame.pack_forget()
        except ValueError:
            self.dr_frame.pack_forget()

    def create_combobox(self, parent, text, values, tooltip_text=None):
        frame = ttk.Frame(parent)
        frame.pack(fill='x', pady=2)
        ttk.Label(frame, text=text, width=12).pack(side='left')
        var = tk.StringVar(value=values[0])
        combo = ttk.Combobox(frame, textvariable=var, values=values, state='readonly', height=10)
        combo.pack(side='left', fill='x', expand=True, padx=5)
        if tooltip_text:
            help_label = ttk.Label(frame, text=" (?)", cursor="question_arrow")
            help_label.pack(side='right')
            Tooltip(help_label, tooltip_text)
        return var

    def toggle_feature_slider(self, *args):
        shape = self.class_shape.get()
        # Custom classification is best visualized in 2D or 3D
        if shape == "从Sklearn加载...":
            self.n_features_entry.config(state='disabled')
            self.n_samples_entry.config(state='disabled')
            self.noise_level_entry.config(state='disabled') # Noise is inherent in the dataset
            self.custom_class_frame.pack_forget()
            self.n_classes_entry.config(state='disabled')
            self.class_sep_entry.container.pack_forget()
        elif shape in ["Moons", "Circles"]:
            self.n_features_var.set("2")
            self.n_features_entry.config(state='disabled')
            self.n_samples_entry.config(state='normal')
            self.noise_level_entry.config(state='normal')
            self.custom_class_frame.pack_forget()
            self.n_classes_entry.config(state='disabled')
            self.class_sep_entry.container.pack_forget()
        elif shape == "自定义":
             # Allow user to set dimension, but it's often best at 2 or 3 for viz
            self.n_features_entry.config(state='normal')
            self.n_samples_entry.config(state='normal')
            self.noise_level_entry.config(state='normal')
            self.custom_class_frame.pack(fill='x', pady=2)
            self.n_classes_entry.config(state='disabled') # n_classes is implicit
            self.class_sep_entry.container.pack_forget() # class_sep is not applicable
        else: # Blobs
            self.n_features_entry.config(state='normal')
            self.n_samples_entry.config(state='normal')
            self.noise_level_entry.config(state='normal')
            self.custom_class_frame.pack_forget()
            self.n_classes_entry.config(state='normal')
            self.class_sep_entry.container.pack(fill='x', pady=2)

    def toggle_sklearn_loader(self, ptype):
        if ptype == 'classification':
            if self.class_shape.get() == "从Sklearn加载...":
                self.sklearn_class_frame.pack(fill='x', pady=2)
            else:
                self.sklearn_class_frame.pack_forget()
        elif ptype == 'regression':
            if self.reg_func.get() == "从Sklearn加载...":
                self.sklearn_reg_frame.pack(fill='x', pady=2)
            else:
                self.sklearn_reg_frame.pack_forget()

    def update_custom_class_labels(self, *args):
        mode = self.custom_class_mode.get()
        if mode == 'region':
            self.custom_class_label.config(text="区域 (不等式, 每行一类):")
            self.background_checkbox.config(state='normal')
        else: # boundary
            self.custom_class_label.config(text="边界 (等式, 每行一条):")
            self.background_checkbox.config(state='disabled')

    def toggle_custom_func(self, *args):
        if self.reg_func.get() == "自定义":
            self.custom_func_frame.pack(fill='x', pady=2)

    def update_ui(self, *args):
        ptype = self.problem_type.get()
        
        # Hide all parameter frames first
        self.common_params_frame.pack_forget()
        self.class_frame.pack_forget()
        self.reg_frame.pack_forget()

        if ptype == "classification":
            self.common_params_frame.pack(fill='x')
            self.class_frame.pack(fill='x')
            self.btn_generate.config(text="生成并绘图")
            # Trigger updates. The callbacks will handle the rest.
            self.on_class_shape_change()
        elif ptype == "regression":
            self.common_params_frame.pack(fill='x')
            self.reg_frame.pack(fill='x')
            self.n_features_entry.config(state='normal') # Ensure enabled
            self.btn_generate.config(text="生成并绘图")
            self.toggle_sklearn_loader('regression')
            
    def generate_and_plot(self):
        try:
            ptype = self.problem_type.get()
            
            # --- Load Sklearn Data if selected ---
            shape = self.class_shape.get() if ptype == "classification" else ""
            func = self.reg_func.get() if ptype == "regression" else ""

            if (ptype == "classification" and shape == "从Sklearn加载...") or \
               (ptype == "regression" and func == "从Sklearn加载..."):
                
                if ptype == "classification":
                    name = self.sklearn_class_loader.get()
                    if "Digits" in name: dataset = load_digits()
                    elif "Iris" in name: dataset = load_iris()
                    elif "Breast Cancer" in name: dataset = load_breast_cancer()
                    elif "Wine" in name: dataset = load_wine()
                    else: raise ValueError("未知的Sklearn分类数据集")
                else: # Regression
                    name = self.sklearn_reg_loader.get()
                    if "California Housing" in name: dataset = fetch_california_housing()
                    elif "Diabetes" in name: dataset = load_diabetes()
                    else: raise ValueError("未知的Sklearn回归数据集")

                self.X, self.y = dataset.data, dataset.target
                self.n_samples_var.set(str(self.X.shape[0]))
                self.n_features_var.set(str(self.X.shape[1]))
                self.noise_level_var.set("0.0") # No artificial noise

                # Now, proceed to the common pipeline for plotting
                features = self.X.shape[1]
                X_to_plot, y_to_plot, title_prefix = self.prepare_plot_data(self.X, self.y, features)
                self.generate_filename() # Generate name after setting params
                self.plot_data(X_to_plot, y_to_plot, title_prefix=title_prefix, dataset_name=name)
                return

            # --- Parameter Parsing with Error Handling for generated data ---
            try:
                samples = int(self.n_samples_var.get())
                features = int(self.n_features_var.get())
                noise_level = float(self.noise_level_var.get())
            except ValueError:
                messagebox.showerror("输入错误", "通用参数（样本数量, 特征维度, 噪声水平）必须是有效的数字。")
                return
            
            if ptype == "classification":
                try:
                    classes = int(self.n_classes_var.get())
                    sep = float(self.class_sep_var.get())
                except ValueError:
                    messagebox.showerror("输入错误", "分类参数（类别数量, 类别间距）必须是有效的数字。")
                    return

                shape = self.class_shape.get()
                
                # For Moons and Circles, features must be 2
                if shape in ["Moons", "Circles"] and features != 2:
                    messagebox.showwarning("参数警告", f"{shape} 形状仅支持2维特征。已自动设置为2。")
                    features = 2
                    self.n_features_var.set("2")
                
                if shape == "Blobs":
                    # For blobs, sklearn's cluster_std is a better noise control
                    self.X, self.y = make_blobs(n_samples=samples, n_features=features, centers=classes, 
                                                 cluster_std=noise_level + sep, random_state=42, center_box=(-10, 10))
                else: # Moons, Circles, and Custom
                    # Generate clean data first, noise will be applied later
                    clean_X, clean_y = self.generate_clean_classification_data(shape, samples, features, classes, sep)
                    if clean_X is None: return # Error handled in sub-function
                    self.X, self.y = clean_X, clean_y

            elif ptype == "regression":
                # ... (regression data generation logic, generate clean data) ...
                func = self.reg_func.get()
                
                # Generate clean data first for regression as well
                self.X, self.y = self.generate_clean_regression_data(func, samples, features)
                if self.X is None: return

            # --- Apply Noise --- (Moved to correct indentation level)
            if not (ptype == "classification" and shape == "Blobs"):
                self.X, self.y = self.apply_noise(self.X, self.y, ptype)

            # --- Auto-generate filename ---
            self.generate_filename()

            # --- Prepare for Visualization (Common path for all data) ---
            X_to_plot, y_to_plot, title_prefix = self.prepare_plot_data(self.X, self.y, features)
            self.plot_data(X_to_plot, y_to_plot, title_prefix=title_prefix)

        except Exception as e:
            messagebox.showerror("错误", f"生成数据时出错: {e}")
            
    def generate_filename(self):
        try:
            ptype = self.problem_type.get()
            n_samples = int(self.n_samples_var.get())
            n_features = int(self.n_features_var.get())
            
            parts = []
            
            # Problem Type
            type_map = {"classification": "clf", "regression": "reg", "sklearn": "skl"}
            parts.append(type_map.get(ptype, "data"))

            # Shape/Function
            if ptype == "classification":
                shape = self.class_shape.get()
                parts.append(shape.lower())
                if shape == "自定义":
                    mode = self.custom_class_mode.get()
                    parts.append(mode[:3]) # reg or bnd
                elif shape == "从Sklearn加载...":
                    name = self.sklearn_class_loader.get()
                    parts.append(name.split(' ')[0].lower())
            elif ptype == "regression":
                func = self.reg_func.get()
                parts.append(func.lower())
                if func == "自定义":
                    # formula_str = self.latex_var.get()
                    # try:
                    #     expr = parse_expr(formula_str)
                    #     pretty_expr = sympy.latex(expr, mode='inline')
                    #     # Sympy might already return a string with delimiters, so we check first.
                    #     if not pretty_expr.strip().startswith('$'):
                    #         title = f"${pretty_expr}$"
                    #     else:
                    #         title = pretty_expr
                    # except Exception:
                    #     title = "自定义回归函数 (公式错误)"
                    pass # No direct formula for regression Sklearn datasets
                elif func == "从Sklearn加载...":
                    name = self.sklearn_reg_loader.get()
                    parts.append(name.split(' ')[0].lower())
            else: # sklearn (This path is now deprecated but kept for safety)
                name = self.sklearn_dataset_name.get()
                parts.append(name.split(' ')[0].lower())

            # Core parameters
            parts.append(f"{n_samples}s")
            parts.append(f"{n_features}f")

            # Noise
            noise_level = float(self.noise_level_var.get())
            if noise_level > 0:
                noise_mode = self.noise_mode_var.get()
                mode_map = {"标签翻转": "flip", "全局离群点": "out", "边界高斯模糊": "blur"}
                parts.append(f"{mode_map.get(noise_mode, 'noise')}{noise_level:.2f}".replace('.', ''))

            filename = "_".join(parts) + ".csv"
            self.filename_var.set(filename)

        except Exception:
            # If any parameter is invalid, just fallback to a default name
            self.filename_var.set("generated_dataset.csv")

    def create_domain_controls(self, parent, tooltip_text=None):
        frame = ttk.Frame(parent)
        
        if tooltip_text:
            self.add_tooltip(frame, tooltip_text)

        # Shape selection
        shape_frame = ttk.Frame(frame)
        shape_frame.pack(fill='x')
        ttk.Label(shape_frame, text="输入域形状:", width=12).pack(side='left')
        domain_var = tk.StringVar(value="超立方体")
        combo = ttk.Combobox(shape_frame, textvariable=domain_var, values=["超立方体", "超球体"], state='readonly', width=10)
        combo.pack(side='left')

        # Range/Radius controls
        range_frame = ttk.Frame(frame)
        range_frame.pack(fill='x', pady=(2,0))
        range_label = ttk.Label(range_frame, text="范围/半径:", width=12)
        range_label.pack(side='left')
        min_var = tk.DoubleVar(value=-10.0)
        max_var = tk.DoubleVar(value=10.0)
        entry_min = ttk.Entry(range_frame, textvariable=min_var, width=6)
        entry_min.pack(side='left')
        label_to = ttk.Label(range_frame, text="至")
        label_to.pack(side='left', padx=2)
        entry_max = ttk.Entry(range_frame, textvariable=max_var, width=6)
        entry_max.pack(side='left')

        def update_labels(*args):
            if domain_var.get() == "超立方体":
                range_label.config(text="范围:")
                label_to.pack(side='left', padx=2)
                entry_max.pack(side='left')
            else: # 超球体
                range_label.config(text="中心/半径:")
                label_to.pack_forget()
                entry_max.pack_forget()

        domain_var.trace("w", update_labels)
        update_labels() # Initial setup
        return frame, domain_var, min_var, max_var
        
    def create_output_clip_controls(self, parent):
        frame = ttk.Frame(parent)
        clip_var = tk.BooleanVar(value=False)
        checkbox = ttk.Checkbutton(frame, text="裁剪输出范围:", variable=clip_var)
        checkbox.pack(side='left')
        min_var = tk.DoubleVar(value=-10.0)
        max_var = tk.DoubleVar(value=10.0)
        entry_min = ttk.Entry(frame, textvariable=min_var, width=6)
        entry_min.pack(side='left', padx=(0,2))
        ttk.Label(frame, text="至").pack(side='left', padx=2)
        entry_max = ttk.Entry(frame, textvariable=max_var, width=6)
        entry_max.pack(side='left')
        
        def toggle_entries():
            state = 'normal' if clip_var.get() else 'disabled'
            entry_min.config(state=state)
            entry_max.config(state=state)
        
        checkbox.config(command=toggle_entries)
        toggle_entries() # Set initial state
        return frame, clip_var, min_var, max_var

    def generate_clean_classification_data(self, shape, samples, features, classes, sep):
        if shape == "Moons":
            return make_moons(n_samples=samples, noise=0, random_state=42) # Noise applied later
        elif shape == "Circles":
            return make_circles(n_samples=samples, noise=0, factor=0.5, random_state=42)
        elif shape == "自定义":
            # NOTE: Data point generation (self.X) is now handled in the main generate_and_plot function.
            # This function now only calculates `y` for a given `X`.
            X = self.X
            y = np.full(X.shape[0], -1, dtype=int)
            formulas = self.custom_class_text.get("1.0", tk.END).strip().split('\n')
            formulas = [f.strip() for f in formulas if f.strip()]
            if not formulas: return None, None # Already checked, but as a safeguard

            mode = self.custom_class_mode.get()

            feature_vars = symbols(f'x_1:{X.shape[1]+1}')
            local_dict = {s.name: s for s in feature_vars}
            defined_symbols = set(feature_vars)

            if mode == 'region':
                for i, formula in enumerate(formulas):
                    # ... (validation and calculation logic) ...
                    expr = parse_expr(formula, local_dict=local_dict)
                    used_symbols = expr.free_symbols
                    undefined_symbols = used_symbols - defined_symbols
                    if undefined_symbols:
                        raise ValueError(f"公式 '{formula}' 中使用了未定义的变量: {', '.join(str(s) for s in undefined_symbols)}. "
                                         f"当前特征维度为 {features}，只能使用 x_1 到 x_{features}。")
                    func_callable = lambdify(feature_vars, expr, 'numpy')
                    result = func_callable(*X.T)
                    if not isinstance(result, np.ndarray): result = np.full(X.shape[0], result)
                    y[result] = i
                
                if not self.include_background_var.get():
                    valid_indices = y != -1
                    X, y = X[valid_indices], y[valid_indices]
                else:
                    y[y == -1] = len(formulas)

            else: # boundary mode
                y = np.zeros(samples, dtype=int)
                for i, formula in enumerate(formulas):
                    processed_formula = formula
                    # --- Intelligent equation handling ---
                    # Replace == with = to standardize, then split
                    if "==" in processed_formula:
                        processed_formula = processed_formula.replace("==", "=", 1)
                    
                    parts = processed_formula.split('=')
                    if len(parts) == 2: # It's an equation like A = B
                        lhs = parts[0].strip()
                        rhs = parts[1].strip()
                        if not (lhs and rhs):
                             raise ValueError(f"等式 '{formula}' 格式不正确。")
                        processed_formula = f"({lhs}) - ({rhs})"
                    elif len(parts) > 2:
                        raise ValueError(f"等式 '{formula}' 包含多个 '='。")
                    
                    # ... (validation and calculation logic) ...
                    expr = parse_expr(processed_formula, local_dict=local_dict)
                    used_symbols = expr.free_symbols
                    undefined_symbols = used_symbols - defined_symbols
                    if undefined_symbols:
                        raise ValueError(f"公式 '{formula}' 中使用了未定义的变量: {', '.join(str(s) for s in undefined_symbols)}. "
                                         f"当前特征维度为 {features}，只能使用 x_1 到 x_{features}。")
                    func_callable = lambdify(feature_vars, expr, 'numpy')
                    signs_binary = (func_callable(*X.T) > 0).astype(int)
                    y += signs_binary * (2**i)
            return X, y
        return None, None # Should not happen

    def generate_clean_regression_data(self, func, samples, features):
        try:
            if func == "自定义":
                formula = self.latex_var.get()
                if not formula:
                    messagebox.showerror("错误", "自定义函数公式不能为空。")
                    return None, None
                
                # --- Get and validate output mode settings ---
                output_mode = self.output_mode_var.get()
                y_min, y_max = -np.inf, np.inf
                if output_mode != "无限制":
                    try:
                        y_min = self.output_min_var.get()
                        y_max = self.output_max_var.get()
                        if y_min >= y_max:
                            messagebox.showerror("范围错误", "输出范围的下限必须小于上限。")
                            return None, None
                    except tk.TclError:
                        messagebox.showerror("输入错误", "输出范围必须是有效的数字。")
                        return None, None

                # --- Prepare sympy function ---
                feature_vars = symbols(f'x_1:{features+1}')
                local_dict = {s.name: s for s in feature_vars}
                defined_symbols = set(feature_vars)
                expr = parse_expr(formula, local_dict=local_dict)
                used_symbols = expr.free_symbols
                undefined_symbols = used_symbols - defined_symbols
                if undefined_symbols:
                    raise ValueError(f"公式中使用了未定义的变量: {', '.join(str(s) for s in undefined_symbols)}. "
                                     f"当前特征维度为 {features}，只能使用 x_1 到 x_{features}。")
                func_callable = lambdify(feature_vars, expr, 'numpy')

                # --- Get and validate input domain settings ---
                domain_shape = self.reg_domain_var.get()
                min_val, max_val = self.reg_min_var.get(), self.reg_max_var.get()
                if domain_shape == "超立方体" and min_val >= max_val:
                    messagebox.showerror("范围错误", "输入域范围的下限必须小于上限。")
                    return None, None
                
                # --- Generate X and Y based on output mode ---
                if output_mode == "拒绝采样":
                    X_candidates, y_candidates = [], []
                    points_found = 0
                    max_tries = samples * 20 # Deadlock protection
                    current_tries = 0
                    
                    while points_found < samples and current_tries < max_tries:
                        batch_size = (samples - points_found) * 2 # Generate more candidates to be efficient
                        current_tries += batch_size

                        if domain_shape == "超立方体":
                            X_batch = np.random.uniform(min_val, max_val, (batch_size, features))
                        else: # 超球体
                            radius = max_val; center = min_val
                            X_batch_candidates = []
                            needed = batch_size
                            while len(X_batch_candidates) < needed:
                                points = np.random.uniform(center - radius, center + radius, (needed, features))
                                distances = np.linalg.norm(points - center, axis=1)
                                X_batch_candidates.extend(points[distances <= radius])
                            X_batch = np.array(X_batch_candidates)[:needed]
                        
                        if len(X_batch) == 0: continue
                        
                        y_batch = func_callable(*X_batch.T)
                        
                        valid_indices = (y_batch >= y_min) & (y_batch <= y_max)
                        X_candidates.append(X_batch[valid_indices])
                        y_candidates.append(y_batch[valid_indices])
                        points_found += len(X_candidates[-1])

                    if points_found < samples:
                        messagebox.showwarning("生成警告", f"无法在指定输出范围内生成足够的数据点 ({points_found}/{samples})。\n"
                                                      "请检查函数或放宽输出范围。")
                        if not X_candidates: return None, None
                    
                    X = np.vstack(X_candidates)[:samples]
                    y = np.hstack(y_candidates)[:samples]

                else: # Unrestricted or Clip mode
                    if domain_shape == "超立方体":
                        X = np.random.uniform(min_val, max_val, (samples, features))
                    else: # 超球体 (Rejection sampling for input domain only)
                        radius = max_val; center = min_val
                        points_found = 0; X_candidates = []
                        while points_found < samples:
                            batch_size = (samples - points_found) * 2 
                            points = np.random.uniform(center - radius, center + radius, (batch_size, features))
                            distances = np.linalg.norm(points - center, axis=1)
                            inside_points = points[distances <= radius]
                            X_candidates.append(inside_points)
                            points_found += len(inside_points)
                        X = np.vstack(X_candidates)[:samples]

                    y = func_callable(*X.T)
                    if output_mode == "裁剪":
                        np.clip(y, y_min, y_max, out=y)

                return X, y

            else: # Pre-defined functions
                X = np.sort(np.random.uniform(-10, 10, samples)).reshape(-1, 1)
                if func == "线性":
                    y = 2 * X.flatten() + 3
                elif func == "二次方":
                    y = 0.1 * X.flatten()**2 - X.flatten() - 2
                elif func == "正弦":
                    y = np.sin(X.flatten()) * 5
                
                if features > 1:
                    extra_features = np.random.uniform(-10, 10, (samples, features - 1))
                    X = np.hstack([X, extra_features])
                return X, y

        except (tk.TclError, ValueError) as e:
            messagebox.showerror("输入错误", f"回归参数无效: {e}")
            return None, None

    def apply_noise(self, X, y, ptype):
        if X is None or len(X) == 0:
            return X, y

        try:
            noise_level = float(self.noise_level_var.get())
            if noise_level <= 0: return X, y
            noise_mode = self.noise_mode_var.get()
        except ValueError:
            messagebox.showerror("输入错误", "噪声水平必须是有效的数字。")
            return X, y

        if noise_mode == "标签翻转":
            if ptype == "classification":
                n_flip = int(noise_level * len(X))
                flip_indices = np.random.choice(len(X), n_flip, replace=False)
                max_class = y.max()
                if max_class > 0:
                    y[flip_indices] = np.random.randint(0, max_class + 1, n_flip)
            else: # For regression, add random value to target
                y += np.random.normal(0, noise_level * 5, size=y.shape)
            return X, y

        elif noise_mode == "全局离群点":
            n_outliers = int(noise_level * len(X))
            min_val, max_val = X.min(), X.max() # Use data range for outliers
            outliers_X = np.random.uniform(min_val, max_val, (n_outliers, X.shape[1]))
            
            if ptype == "classification":
                max_class = y.max() if len(y) > 0 else 0
                outliers_y = np.full(n_outliers, max_class + 1) # Assign a new "outlier" class
                return np.vstack([X, outliers_X]), np.hstack([y, outliers_y])
            else: # Regression
                outliers_y = np.random.uniform(y.min(), y.max(), n_outliers)
                return np.vstack([X, outliers_X]), np.hstack([y, outliers_y])

        elif noise_mode == "边界高斯模糊":
            # Displace X features with Gaussian noise. Not applicable to 1D regression y value.
            X += np.random.normal(0, noise_level, X.shape)
            if ptype == "regression": # Also add noise to y for regression
                 y += np.random.normal(0, noise_level * 5, size=y.shape)
            return X, y
            
        return X, y
            
    def plot_data(self, X_plot, y_plot, dataset_name=None, title_prefix=""):
        self.fig.clear() # Clear the entire figure to handle subplot changes
        if X_plot is None or len(X_plot) == 0:
            self.ax = self.fig.add_subplot(111)
            self.ax.set_title("请先生成/加载数据")
            self.canvas.draw()
            return
        
        # Special case for digits dataset (uses original self.X)
        if dataset_name and "digits" in dataset_name:
            self.fig.suptitle("手写数字数据集 (前10个样本)")
            axes = self.fig.subplots(2, 5)
            for i, ax in enumerate(axes.flat):
                if i < len(self.X) and i < 10:
                    ax.imshow(self.X[i].reshape(8, 8), cmap='gray')
                    ax.set_title(f"Label: {self.y[i]}")
                ax.set_xticks([])
                ax.set_yticks([])
            self.fig.tight_layout(rect=[0, 0, 1, 0.95]) # Adjust layout to make space for suptitle
            self.canvas.draw()
            return
            
        features = X_plot.shape[1]
        
        # For all other plots, create axes based on feature count
        if features == 3:
            self.ax = self.fig.add_subplot(111, projection='3d')
        else:
            self.ax = self.fig.add_subplot(111)

        ptype = self.problem_type.get()
        # Note: y_plot can be continuous for regression or discrete for classification
        is_classification = ptype != "regression"
        
        if features >= 3: # Handles 3D case for both original and reduced data
            if is_classification:
                self.ax.scatter(X_plot[:, 0], X_plot[:, 1], X_plot[:, 2], c=y_plot, cmap=plt.cm.viridis, alpha=0.8, edgecolors='k')
                self.ax.set_xlabel("Feature 1")
                self.ax.set_ylabel("Feature 2")
                if hasattr(self.ax, 'set_zlabel'):
                    self.ax.set_zlabel("Feature 3")
            else: # regression
                # Plotting first two features vs target for regression
                self.ax.scatter(X_plot[:, 0], X_plot[:, 1], y_plot, alpha=0.7)
                self.ax.set_xlabel("Feature 1")
                self.ax.set_ylabel("Feature 2")
                if hasattr(self.ax, 'set_zlabel'):
                    self.ax.set_zlabel("Target")
        elif features == 2:
            if is_classification:
                scatter = self.ax.scatter(X_plot[:, 0], X_plot[:, 1], c=y_plot, cmap=plt.cm.viridis, alpha=0.8, edgecolors='k')
                try:
                    self.ax.legend(*scatter.legend_elements(), title="类别")
                except (ValueError, TypeError): # Handle cases with too many classes or other legend issues
                    pass
            else: # regression
                self.ax.scatter(X_plot[:, 0], y_plot, alpha=0.7)
                self.ax.set_title("回归数据 (仅显示第1个特征)")
        else: # features == 1
            if is_classification:
                # For 1D classification, add jitter to y-axis for better visualization
                y_jitter = y_plot + np.random.randn(len(y_plot)) * 0.1
                self.ax.scatter(X_plot[:, 0], y_jitter, c=y_plot, cmap=plt.cm.viridis, alpha=0.8)
            else: # regression
                # For regression, plot the true function if it's not custom
                if ptype == "regression" and self.reg_func.get() != "自定义" and self.X.shape[1] == 1:
                    x_line = np.linspace(self.X.min(), self.X.max(), 200)
                    if self.reg_func.get() == "线性":
                        y_line = 2 * x_line + 3
                    elif self.reg_func.get() == "二次方":
                        y_line = 0.1 * x_line**2 - x_line - 2
                    elif self.reg_func.get() == "正弦":
                        y_line = np.sin(x_line) * 5
                    self.ax.plot(x_line, y_line, color='r', linestyle='--', label="真实函数")
                    self.ax.legend()
                
                self.ax.scatter(X_plot, y_plot, alpha=0.7)
        
        self.ax.grid(True)
        
        title = dataset_name
        if not title:
            if self.problem_type.get() == "regression" and self.reg_func.get() == "自定义":
                formula_str = self.latex_var.get()
                try:
                    expr = parse_expr(formula_str)
                    pretty_expr = sympy.latex(expr, mode='inline')
                    # Sympy might already return a string with delimiters, so we check first.
                    if not pretty_expr.strip().startswith('$'):
                        title = f"${pretty_expr}$"
                    else:
                        title = pretty_expr
                except Exception:
                    title = "自定义回归函数 (公式错误)"
            else:
                 title = f"{self.problem_type.get().capitalize()} Dataset"

        self.ax.set_title(title_prefix + title)
        self.canvas.draw()

    def prepare_plot_data(self, X, y, features):
        """Handles PCA降维 if necessary."""
        X_to_plot, y_to_plot = X, y
        title_prefix = ""
        if features > 3:
            try:
                target_dim = int(self.dr_target_dim_var.get())
                pca = PCA(n_components=target_dim)
                X_to_plot = pca.fit_transform(X)
                title_prefix = f"PCA降维至{target_dim}D: "
            except Exception as e:
                messagebox.showerror("降维失败", f"PCA降维时出错: {e}")
                return None, None, ""
        return X_to_plot, y_to_plot, title_prefix

    def generate_filename(self):
        try:
            ptype = self.problem_type.get()
            n_samples = int(self.n_samples_var.get())
            n_features = int(self.n_features_var.get())
            
            parts = []
            
            # Problem Type
            type_map = {"classification": "clf", "regression": "reg", "sklearn": "skl"}
            parts.append(type_map.get(ptype, "data"))

            # Shape/Function
            if ptype == "classification":
                shape = self.class_shape.get()
                parts.append(shape.lower())
                if shape == "自定义":
                    mode = self.custom_class_mode.get()
                    parts.append(mode[:3]) # reg or bnd
                elif shape == "从Sklearn加载...":
                    name = self.sklearn_class_loader.get()
                    parts.append(name.split(' ')[0].lower())
            elif ptype == "regression":
                func = self.reg_func.get()
                parts.append(func.lower())
                if func == "自定义":
                    # formula_str = self.latex_var.get()
                    # try:
                    #     expr = parse_expr(formula_str)
                    #     pretty_expr = sympy.latex(expr, mode='inline')
                    #     # Sympy might already return a string with delimiters, so we check first.
                    #     if not pretty_expr.strip().startswith('$'):
                    #         title = f"${pretty_expr}$"
                    #     else:
                    #         title = pretty_expr
                    # except Exception:
                    #     title = "自定义回归函数 (公式错误)"
                    pass # No direct formula for regression Sklearn datasets
                elif func == "从Sklearn加载...":
                    name = self.sklearn_reg_loader.get()
                    parts.append(name.split(' ')[0].lower())
            else: # sklearn (This path is now deprecated but kept for safety)
                name = self.sklearn_dataset_name.get()
                parts.append(name.split(' ')[0].lower())

            # Core parameters
            parts.append(f"{n_samples}s")
            parts.append(f"{n_features}f")

            # Noise
            noise_level = float(self.noise_level_var.get())
            if noise_level > 0:
                noise_mode = self.noise_mode_var.get()
                mode_map = {"标签翻转": "flip", "全局离群点": "out", "边界高斯模糊": "blur"}
                parts.append(f"{mode_map.get(noise_mode, 'noise')}{noise_level:.2f}".replace('.', ''))

            filename = "_".join(parts) + ".csv"
            self.filename_var.set(filename)

        except Exception:
            # If any parameter is invalid, just fallback to a default name
            self.filename_var.set("generated_dataset.csv")

    def save_data(self):
        if self.X is None:
            messagebox.showwarning("警告", "没有可保存的数据。请先生成数据。")
            return
            
        filename = self.filename_var.get()
        if not filename:
            messagebox.showerror("错误", "请输入文件名。")
            return
            
        try:
            data_to_save = np.c_[self.X, self.y]
            n_features = self.X.shape[1]
            columns = [f"feature_{i+1}" for i in range(n_features)] + ["target"]
            df = pd.DataFrame(data_to_save, columns=columns)
            
            save_path = filedialog.asksaveasfilename(
                initialfile=filename,
                defaultextension=".csv",
                filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
            )
            
            if save_path:
                df.to_csv(save_path, index=False)
                messagebox.showinfo("成功", f"数据集已成功保存到:\n{save_path}")
                
        except Exception as e:
            messagebox.showerror("保存失败", f"保存文件时出错: {e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = DatasetGeneratorApp(root)
    root.mainloop()
