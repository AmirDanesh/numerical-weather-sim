# Technical Report: High-Performance Numerical Weather Simulation

## گزارش فنی: سیستم شبیه‌سازی عددی آب‌وهوا با کارایی بالا

**نویسنده:** تیم توسعه  
**تاریخ:** فوریه 2026  
**نسخه:** 1.0

---

## 1. مقدمه

این گزارش فنی، جزئیات طراحی و پیاده‌سازی سیستم شبیه‌سازی عددی آب‌وهوا با کارایی بالا را شرح می‌دهد. این سیستم برای حل معادلات دینامیک جوی با استفاده از روش‌های تفاضل محدود طراحی شده و قابلیت اجرا بر روی معماری‌های محاسباتی مدرن شامل CPU چند هسته‌ای و GPU را دارد.

## 2. معادلات حاکم

### 2.1 معادلات آب کم‌عمق (Shallow Water Equations)

معادلات آب کم‌عمق دوبعدی به صورت زیر هستند:

#### معادله پیوستگی:
$$\frac{\partial h}{\partial t} + \frac{\partial (hu)}{\partial x} + \frac{\partial (hv)}{\partial y} = 0$$

#### معادله تکانه در جهت x:
$$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} - fv = -g\frac{\partial h}{\partial x} + \nu\nabla^2 u$$

#### معادله تکانه در جهت y:
$$\frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + fu = -g\frac{\partial h}{\partial y} + \nu\nabla^2 v$$

که در آن:
- $h$: ارتفاع سیال (m)
- $u, v$: مؤلفه‌های سرعت (m/s)
- $f$: پارامتر کوریولیس (s⁻¹)
- $g$: شتاب گرانش (m/s²)
- $\nu$: ضریب ویسکوزیته (m²/s)

### 2.2 معادله انتقال-پخش (Advection-Diffusion)

$$\frac{\partial \phi}{\partial t} + u\frac{\partial \phi}{\partial x} + v\frac{\partial \phi}{\partial y} = \kappa \left(\frac{\partial^2 \phi}{\partial x^2} + \frac{\partial^2 \phi}{\partial y^2}\right)$$

که در آن $\phi$ کمیت اسکالر (مثل دما یا غلظت) و $\kappa$ ضریب پخش است.

### 2.3 معادله انتقال حرارت

$$\frac{\partial T}{\partial t} + \mathbf{v} \cdot \nabla T = \alpha \nabla^2 T + Q$$

که در آن:
- $T$: دما (K)
- $\alpha$: ضریب پخش حرارتی (m²/s)
- $Q$: منبع/چاه حرارتی

## 3. روش‌های عددی

### 3.1 گسسته‌سازی مکانی

از روش تفاضل محدود مرکزی مرتبه دوم استفاده می‌کنیم:

#### مشتق مرتبه اول:
$$\left(\frac{\partial \phi}{\partial x}\right)_i \approx \frac{\phi_{i+1} - \phi_{i-1}}{2\Delta x}$$

#### مشتق مرتبه دوم (لاپلاسین):
$$\left(\frac{\partial^2 \phi}{\partial x^2}\right)_i \approx \frac{\phi_{i+1} - 2\phi_i + \phi_{i-1}}{\Delta x^2}$$

#### لاپلاسین دوبعدی:
$$\nabla^2 \phi_{i,j} \approx \frac{\phi_{i+1,j} + \phi_{i-1,j} + \phi_{i,j+1} + \phi_{i,j-1} - 4\phi_{i,j}}{\Delta x^2}$$

### 3.2 انتگرال‌گیری زمانی

سه طرح انتگرال‌گیری زمانی پیاده‌سازی شده است:

#### روش اویلر صریح (مرتبه اول):
$$\phi^{n+1} = \phi^n + \Delta t \cdot F(\phi^n)$$

#### روش رانگ-کوتای مرتبه دوم (RK2):
$$k_1 = F(\phi^n)$$
$$k_2 = F(\phi^n + \frac{\Delta t}{2} k_1)$$
$$\phi^{n+1} = \phi^n + \Delta t \cdot k_2$$

#### روش رانگ-کوتای مرتبه چهارم (RK4):
$$k_1 = F(\phi^n)$$
$$k_2 = F(\phi^n + \frac{\Delta t}{2} k_1)$$
$$k_3 = F(\phi^n + \frac{\Delta t}{2} k_2)$$
$$k_4 = F(\phi^n + \Delta t \cdot k_3)$$
$$\phi^{n+1} = \phi^n + \frac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$$

### 3.3 شرط پایداری CFL

شرط کورانت-فریدریش-لوی برای پایداری عددی:

$$CFL = \frac{c \cdot \Delta t}{\Delta x} \leq 1$$

که در آن $c = \sqrt{gh}$ سرعت موج گرانشی است.

برای معادلات آب کم‌عمق:
$$\Delta t \leq \frac{\Delta x}{\sqrt{gh_{max}} + |u|_{max} + |v|_{max}}$$

## 4. شرایط مرزی

### 4.1 شرط مرزی دوره‌ای (Periodic)
$$\phi_{0,j} = \phi_{N_x,j}, \quad \phi_{N_x+1,j} = \phi_{1,j}$$
$$\phi_{i,0} = \phi_{i,N_y}, \quad \phi_{i,N_y+1} = \phi_{i,1}$$

### 4.2 شرط مرزی دیریکله
$$\phi_{boundary} = \phi_{prescribed}$$

### 4.3 شرط مرزی نویمان
$$\frac{\partial \phi}{\partial n}\bigg|_{boundary} = 0$$

## 5. محاسبات موازی

### 5.1 موازی‌سازی CPU

از کتابخانه Numba با کامپایل JIT استفاده می‌کنیم:

```python
@njit(parallel=True)
def compute_laplacian_parallel(field, dx, dy):
    ny, nx = field.shape
    result = np.zeros_like(field)
    
    for j in prange(1, ny-1):
        for i in range(1, nx-1):
            result[j, i] = (
                (field[j, i+1] - 2*field[j, i] + field[j, i-1]) / dx**2 +
                (field[j+1, i] - 2*field[j, i] + field[j-1, i]) / dy**2
            )
    
    return result
```

### 5.2 شتاب‌دهی GPU

از CuPy برای اجرا بر روی GPU استفاده می‌کنیم:

```python
laplacian_kernel = cp.RawKernel(r'''
extern "C" __global__
void laplacian_2d(const double* field, double* result,
                  int nx, int ny, double inv_dx2, double inv_dy2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i > 0 && i < nx-1 && j > 0 && j < ny-1) {
        int idx = j * nx + i;
        result[idx] = (field[idx+1] - 2*field[idx] + field[idx-1]) * inv_dx2 +
                      (field[idx+nx] - 2*field[idx] + field[idx-nx]) * inv_dy2;
    }
}
''', 'laplacian_2d')
```

## 6. معماری نرم‌افزار

### 6.1 ساختار ماژولار

```
src/
├── core/           # ساختارهای داده پایه
├── solvers/        # حل‌کننده‌های عددی
├── parallel/       # محاسبات موازی
├── io/             # ورودی/خروجی
├── visualization/  # تجسم‌سازی
└── benchmarks/     # عملکردسنجی
```

### 6.2 جریان داده

```
Config → Grid → State → Solver → Output
                  ↑         ↓
                  └─────────┘
```

## 7. نتایج عملکرد

### 7.1 مقیاس‌پذیری قوی (Strong Scaling)

| تعداد Thread | زمان (ثانیه) | Speedup | کارایی |
|--------------|-------------|---------|--------|
| 1            | 46.5        | 1.00x   | 100%   |
| 2            | 24.2        | 1.92x   | 96%    |
| 4            | 12.8        | 3.63x   | 91%    |
| 8            | 7.1         | 6.55x   | 82%    |

### 7.2 مقایسه CPU vs GPU

| اندازه شبکه | CPU (ms/step) | GPU (ms/step) | Speedup |
|-------------|---------------|---------------|---------|
| 256×256     | 12.9          | 0.8           | 16.1x   |
| 512×512     | 52.3          | 2.1           | 24.9x   |
| 1024×1024   | 215.7         | 6.8           | 31.7x   |

## 8. صحت‌سنجی

### 8.1 حفظ جرم
$$\frac{d}{dt}\int\int h \, dx\,dy = 0$$

### 8.2 حفظ انرژی
انرژی کل سیستم (جنبشی + پتانسیل) باید ثابت بماند:
$$E_{total} = \frac{1}{2}\int\int h(u^2 + v^2) \, dx\,dy + \frac{1}{2}g\int\int h^2 \, dx\,dy$$

## 9. نتیجه‌گیری

این سیستم شبیه‌سازی عددی با موفقیت پیاده‌سازی شده و قابلیت‌های زیر را ارائه می‌دهد:

1. حل معادلات آب کم‌عمق و انتقال-پخش
2. شتاب‌دهی قابل توجه با GPU (تا 30x)
3. مقیاس‌پذیری خوب بر روی CPU چند هسته‌ای
4. خروجی در فرمت‌های استاندارد (NetCDF, HDF5)
5. تجسم‌سازی نتایج

## 10. مراجع

1. Durran, D. R. (2010). *Numerical Methods for Fluid Dynamics*
2. Vallis, G. K. (2017). *Atmospheric and Oceanic Fluid Dynamics*
3. Lynch, P. (2008). *The Origins of Computer Weather Prediction*
4. LeVeque, R. J. (2002). *Finite Volume Methods for Hyperbolic Problems*
