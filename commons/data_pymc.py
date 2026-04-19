def build_prompt_generic(model_entry):
    ## NEW
    template_code = model_entry["template_code"]  # from registry
    description = model_entry["description"]

    prompt = f""" # Complete the PyMC model definition within the 'with pm.Model() as m:' block below. Your output must define a complete Bayesian model with appropriate priors, likelihood, and then sample the posterior using, `pm.sample(1000, tune=1000, chains=4, return_inferencedata=True, idata_kwargs={{"log_likelihood": True}})`. Do not include any extra commentary or text outside the code. Follow best practices for expert-level Bayesian modeling.

    {template_code}    
    """

    return prompt

eight_schools_template = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Data
y = np.array([28, 8, -3, 7, -1, 1, 18, 12])
sigma = np.array([15, 10, 16, 11, 9, 11, 10, 18])

with pm.Model() as m:
"""
# Reference: https://www.pymc.io/projects/docs/en/stable/learn/core_notebooks/model_comparison.html

# ---------------------------------------------------------------------------
# Example: Dugongs Growth Model
# ---------------------------------------------------------------------------


gp_template = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Given Data
N = 11  # Number of observations
x = np.array([-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10])
y = np.array([4.75906, 1.59423, 2.99548, 5.27501, 1.66472, 2.24347, 2.8914, 4.08681, 4.60588, 0.802364, 3.92136])
k = np.array([40, 37, 29, 12, 4, 3, 9, 19, 77, 82, 33])

with pm.Model() as m:
"""

dugongs_template = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Data
X = np.array([1, 1.5, 1.5, 1.5, 2.5, 4, 5, 5, 7, 8, 8.5, 9, 9.5, 9.5, 10, 12, 12, 13, 13, 14.5, 15.5, 15.5, 16.5, 17, 22.5, 29, 31.5])
y = np.array([1.8, 1.85, 1.87, 1.77, 2.02, 2.27, 2.15, 2.26, 2.47, 2.19, 2.26, 2.4, 2.39, 2.41, 2.5, 2.32, 2.32, 2.43, 2.47, 2.56, 2.65, 2.47, 2.64, 2.56, 2.7, 2.72, 2.57])

with pm.Model() as m:
"""

# Reference: https://areding.github.io/6420-pymc/unit6/Unit6-missingdata.html

# ---------------------------------------------------------------------------
# Example: Generalized Linear Model (GLM)
# ---------------------------------------------------------------------------
glm_template = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Given Data
nyears = 40  # Number of years
year = np.array([-0.95, -0.9, -0.85, -0.8, -0.75, -0.7, -0.65, -0.6, -0.55, -0.5, -0.45, -0.4, -0.35, -0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1])
C = np.array([27, 42, 35, 55, 61, 19, 41, 74, 43, 42, 73, 37, 48, 49, 19, 72, 30, 18, 31, 71, 63, 51, 48, 73, 49, 54, 43, 59, 30, 24, 62, 55, 51, 47, 14, 27, 45, 20, 26, 19])
N = np.array([43, 83, 53, 91, 95, 24, 62, 91, 64, 57, 97, 56, 74, 66, 28, 92, 40, 23, 46, 96, 91, 75, 71, 100, 72, 77, 64, 68, 43, 32, 97, 92, 75, 84, 22, 58, 81, 37, 45, 39])

with pm.Model() as m:
"""


surgical_template = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Given Data
N = 12  # Number of observations
n = np.array([47, 148, 119, 810, 211, 196, 148, 215, 207, 97, 256, 360])
r = np.array([0, 18, 8, 46, 8, 13, 9, 31, 14, 8, 29, 24])

with pm.Model() as m:
"""



# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------

# datas_info = [
#     {
#         "name": "sesame",
#         "template_code": sesame_template,
#         "reference_samples_path": "reference_samples/sesame.nc",
#         "description": "Experiment where parents are randomly given inducements to expose their children to Sesame Street to test its effect on educational outcomes.",
#         "reference": "https://github.com/stan-dev/example-models/tree/master/ARM/Ch.10"
#     },
#     # {
#     #     "name": "wells",
#     #     "template_code": wells_template,
#     #     "reference_samples_path": "reference_samples/wells.nc",
#     #     "description": "Decisions of households in Bangladesh about whether to change their source of\n          drinking water.",
#     #     "reference": "https://github.com/stan-dev/example-models/tree/master/ARM/Ch.5"
#     # }
# ]

# ---------------------------------------------------------------------------

new_template1 = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Data
x = np.array([0.6355835028602363, 8.948273504276488, 7.722447692966574, 6.62522284353982, 2.587799816000169, 4.4015249373960135, 2.9214464853521815, 8.631034258755935, 0.20584494295802447, 3.745401188473625, 4.319450186421157, 6.075448519014383, 8.154614284548341, 9.488855372533333, 1.195942459383017, 1.5601864044243652, 7.712703466859457, 0.7404465173409036, 8.324426408004218, 1.7052412368729153])
y = np.array([3.7455123657844207, 23.36720810657502, 19.56916852153835, 17.15366965405481, 8.760531487043469, 12.805359685823646, 8.808729670022915, 24.943360158034594, 2.9300144750971353, 10.950550039422232, 11.906517312920736, 18.57480719874649, 22.18352038460404, 25.14769251556717, 5.311916308452033, 5.180794123223401, 20.101733945570153, 3.5833699905132628, 21.781305816243503, 5.937680905014128])

with pm.Model() as m:
"""

new_template2 = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Data
x = np.array([1.1586905952512971, 0.9767211400638387, 5.426960831582485, 5.978999788110851, 1.8340450985343382, 6.118528947223795, 1.0789142699330445, 7.851759613930136, 0.884925020519195, 5.247564316322379, 3.2533033076326436, 5.612771975694963, 6.3755747135521315, 1.4092422497476265, 9.218742350231167, 8.154614284548341, 4.4015249373960135, 6.075448519014383, 3.0424224295953772, 1.8485445552552704])
y = np.array([3.682375070101875, 6.405044962644883, 16.37454483323864, 14.896836039210998, 7.053757736868734, 17.092442645124063, 5.024468923868635, 20.70875371205998, 2.6500088375718827, 14.291248644208178, 11.183192674099148, 14.778193774879917, 16.61825446552862, 3.4156223898078384, 24.615418850383946, 22.18352038460404, 12.805359685823646, 18.57480719874649, 8.404002980111091, 8.311817013948154])

with pm.Model() as m:
"""

new_template3 = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Data
x = np.array([5.4671027934327965, 5.924145688620425, 3.2518332202674705, 0.6355835028602363, 1.8182496720710062, 7.080725777960454, 0.34388521115218396, 1.3949386065204183, 7.2900716804098735, 5.612771975694963, 2.587799816000169, 1.9967378215835974, 3.8867728968948203, 8.324426408004218, 6.118528947223795, 3.1171107608941098, 6.62522284353982, 1.2203823484477883, 2.1233911067827616, 2.713490317738959])
y = np.array([15.754614077382262, 16.14907850988505, 10.416667654411128, 3.7455123657844207, 6.142701729525556, 18.7000574013166, 3.5025358423954804, 5.248401788480935, 20.07162741052166, 14.778193774879917, 8.760531487043469, 6.149130037432224, 10.433678949900813, 21.781305816243503, 17.092442645124063, 10.695571213171373, 17.15366965405481, 4.516244101414228, 7.32174520007026, 7.961664278141722])

with pm.Model() as m:
"""

new_template4 = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Data
x = np.array([0.2541912674409519, 1.5601864044243652, 9.488855372533333, 2.713490317738959, 5.612771975694963, 3.109823217156622, 7.7513282336111455, 7.70967179954561, 0.20584494295802447, 8.872127425763265, 7.080725777960454, 5.978999788110851, 0.884925020519195, 0.05522117123602399, 7.068573438476172, 0.34388521115218396, 2.587799816000169, 1.8182496720710062, 6.232981268275579, 9.699098521619943])
y = np.array([2.4121689679323985, 5.180794123223401, 25.14769251556717, 7.961664278141722, 14.778193774879917, 8.299876372664235, 20.31202285442509, 19.8846650692385, 2.9300144750971353, 24.643694693652485, 18.7000574013166, 14.896836039210998, 2.6500088375718827, 2.1599944937069577, 19.421926446536304, 3.5025358423954804, 8.760531487043469, 6.142701729525556, 17.55628609160074, 26.076497413709543])

with pm.Model() as m:
"""

new_template5 = """
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

# Data
x = np.array([7.70967179954561, 1.2203823484477883, 0.5808361216819946, 1.9967378215835974, 0.7404465173409036, 0.7455064367977082, 1.0789142699330445, 7.068573438476172, 4.56069984217036, 0.45227288910538066, 0.20584494295802447, 4.722149251619493, 4.275410183585496, 1.8182496720710062, 9.656320330745594, 0.34388521115218396, 7.319939418114051, 5.247564316322379, 1.8485445552552704, 2.9122914019804194])
y = np.array([19.8846650692385, 4.516244101414228, 4.429984348946503, 6.149130037432224, 3.5833699905132628, 3.623648886242694, 5.024468923868635, 19.421926446536304, 11.486378863375485, 1.7112579885296482, 2.9300144750971353, 13.71815405598523, 12.529677433780384, 6.142701729525556, 23.722029611564942, 3.5025358423954804, 19.891609321820628, 14.291248644208178, 8.311817013948154, 7.317213556818929])

with pm.Model() as m:
"""


datas_info = [
    {
        "name": "eight_schools",
        "template_code": eight_schools_template,
        "reference_samples_path": "reference_samples/eight_schools.nc",
        "description": "A hierarchical model for the 8-schools data.",
        "reference": "https://www.pymc.io/projects/docs/en/stable/learn/core_notebooks/model_comparison.html"
    },
    {
        "name": "dugongs",
        "template_code": dugongs_template,
        "reference_samples_path": "reference_samples/dugongs.nc",
        "description": "A growth model for dugongs with missing data.",
        "reference": "https://areding.github.io/6420-pymc/unit6/Unit6-missingdata.html"
    },
    {
        "name": "gp",
        "template_code": gp_template,
        "reference_samples_path": "reference_samples/rat_tumor.nc",
        "description": "Simulated data from a Poisson GP model.",
        "reference": "https://github.com/stan-dev/posteriordb/blob/master/posterior_database/models/stan/gp_regr.stan"
    },
    {
        "name": "glm",
        "template_code": glm_template,
        "reference_samples_path": "reference_samples/rat_tumor.nc",
        "description": "Simulated population counts of peregrines in the French Jura over 9 years",
        "reference": "https://github.com/stan-dev/posteriordb/blob/master/posterior_database/models/stan/gp_regr.stan"
    },
    {
        "name": "surgical",
        "template_code": surgical_template,
        "reference_samples_path": "reference_samples/surgical.nc",
        "description": "The mortality rates in 12 hospitals performing cardiac surgery on babies.",
        "reference": "https://github.com/stan-dev/posteriordb/blob/master/posterior_database/models/stan/surgical_model.stan"
    },
]



# datas_info = [
#     {
#         "name": "new_template1",
#         "template_code": new_template1,
#         "reference_samples_path": "reference_samples/new_template1.nc",
#         "description": "A hierarchical model for the 8-schools data.",
#         "reference": "https://www.pymc.io/projects/docs/en/stable/learn/core_notebooks/model_comparison.html"
#     },
#     {
#         "name": "new_template2",
#         "template_code": new_template2,
#         "reference_samples_path": "reference_samples/new_template2.nc",
#         "description": "A growth model for dugongs with missing data.",
#         "reference": "https://areding.github.io/6420-pymc/unit6/Unit6-missingdata.html"
#     },
#     {
#         "name": "new_template3",
#         "template_code": new_template3,
#         "reference_samples_path": "reference_samples/new_template3.nc",
#         "description": "Simulated data from a Poisson GP model.",
#         "reference": "https://github.com/stan-dev/posteriordb/blob/master/posterior_database/models/stan/gp_regr.stan"
#     },
#     {
#         "name": "new_template4",
#         "template_code": new_template4,
#         "reference_samples_path": "reference_samples/new_template4.nc",
#         "description": "Simulated population counts of peregrines in the French Jura over 9 years",
#         "reference": "https://github.com/stan-dev/posteriordb/blob/master/posterior_database/models/stan/gp_regr.stan"
#     },
#     {
#         "name": "new_template5",
#         "template_code": new_template5,
#         "reference_samples_path": "reference_samples/new_template5.nc",
#         "description": "The mortality rates in 12 hospitals performing cardiac surgery on babies.",
#         "reference": "https://github.com/stan-dev/posteriordb/blob/master/posterior_database/models/stan/surgical_model.stan"
#     },
# ]
