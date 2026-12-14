"""Variable selection and imputation for the community-acquired pneumonia cohort.

The preprocessing is split in three stages:

0. Initial cleaning (``initial_cleaning``): corrections of the raw export
   (coding and decimal errors, "no data" tokens, highly correlated columns)
   following the clinician's notes. It is only run on the raw export.
1. Deterministic stage (``preprocess``): drops, recodings and fills that follow
   fixed rules and learn nothing from the data distribution, so they can be
   applied to the whole dataset before any train/test split.
2. Fitted stage (``build_imputation_pipeline``): one-hot encoding, KNN
   imputation and scaling. These learn from the data and must be fitted inside
   each cross-validation training fold to avoid information leakage.

The column lists below follow the schema of the cohort's data export;
``check_schema`` reports any listed column that is missing.

Rows without FGF-23 are dropped by default. With ``keep_unlabelled`` they are
kept for the unsupervised steps (imputation, scaling and dimensionality
reduction can learn from them) while every data-dependent column decision is
still taken on the labelled rows only, so both versions have the same columns
(see ``preprocess_with_unlabelled`` and ``save_cv_folds``).
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "FGF-23"

# Initial cleaning of the raw export, following the clinician's review of the
# variable coding and of the highly correlated variables

# Text used in the raw export to mean "no data"
NULL_TOKENS = ["#NULL!", "sin datos", "Sin datos", "NO HAY MUESTRA"]

# Hours recorded with decimals (e.g. 3.25), rounded to whole hours
HOUR_COLUMNS = [
    "horasPacienteUrgencias", "horasRecibirAntibiotico", "horasPrimeraDosisCS",
    "HoraAdminTtoDia1", "HoraObtencMuestraDia1", "HoraObtencMuestraDia5",
    "HoraAdminAnticoagDia1", "HoraAdminAnticoagDia5",
]

# Yes/no columns coded 0/1 where a 2 is a data-entry error
CODE_2_IS_ERROR = ["tipoVacuna", "vacunaNeumococoNino", "tratamientoInsulina",
                   "sepsisPrevia", "hijos", "estabilidadClinica"]

# Other isolated coding errors: 11 meant 1 ("Sí"); 4 is outside the 0-3 coding
VALUE_FIXES = {"bun": {11: "Sí"}, "tipoDerrameRadiologia": {4: "minimo no puncionado"}}

# Columns with more missing values than this share are removed in the initial cleaning
INITIAL_MISSING_THRESHOLD = 0.95

# Both variables describe altered consciousness; they are merged with a logical OR
MENTAL_STATUS_COLUMNS = ("EstadoMental", "conciencia")
MENTAL_STATUS_MERGED = "EstadoMentalconciencia"

# Highly correlated columns that the clinician marked as redundant or dependent
CORRELATED_COLUMNS_TO_DROP = [
    "distressRespiratorio30", "distressRespiratorio90", "cavitacionRadiologia",
    "insuficienciaCardiaca90", "causaMuerteNeumonia", "complicacionesPulmonares90",
    "DosisHeparina", "DosisAnticoagDia1", "Neutrof", "complicacionesCardiologicas_A",
    "afectacionMultilobarRadiologia", "insuficienciaCardiaca30", "Mort30.fracaso",
    "SOFA.FINAL", "TtoAntiagregDia1", "nauseas", "invasivaRealizadoBas", "imcPeso",
    "TtoAntiagregDia30", "bunDia5", "EstadoMental", "conciencia",
    "insuficienciaCardiaca", "complicacionesCardiologicas30",
]

# Columns with more missing values than this share are removed
MISSING_THRESHOLD = 0.70

# Patient identifier, study-design labels, SPSS leftovers and anonymised free text
ID_AND_ARTIFACT_COLUMNS = [
    "identificador", "CASO.CONTROL", "CASO ECV30DIAS", "filter_$", "etiologiaMixtaText",
]

# FGF-23 is assumed to be measured at admission: everything known later leaks
LEAKAGE_COLUMNS = {
    "follow-up labs": [
        "creatininaDia5", "creatininaDiaAlta", "pcrDia5", "pcrDiaAlta", "procalcitoninaDia5",
        "glucosaDia5", "glucosaDiaAlta", "bunDiaAlta", "naDia5", "naDiaAlta", "kDia5",
        "kDiaAlta", "ldhDia5", "ldhDiaAlta", "ColesterolTotalDia5", "ColesterolLDLDia5",
        "bilirrubinaDia5", "gotDia5", "gotDiaAlta", "gptDia5", "gptDiaAlta", "proBNPDia5",
        "albuminaDia5", "leucocitosDia5", "leucocitosDiaAlta", "neutrofilosDia5",
        "neutrofilosDiaAlta", "linfocitosDia5", "linfocitosDiaAlta", "MonocitosDia5",
        "MonocitosDiaAlta", "EosinofilosDia5", "EosinofilosDiaAlta", "BasofilosDia5",
        "BasofilosDiaAlta", "htoDia5", "htoDiaAlta", "plaquetasDia5", "plaquetasDiaAlta",
        "MPVDia5", "MPVDiaAlta", "fibrinogenoDia5", "fibrinogenoDiaAlta", "ttpaDia5",
        "ttpaDiaAlta", "inrDia5", "inrDiaAlta", "FrecuenciaCardiacaAlta", "ECV30dias"
    ],
    "hospital stay": ["fechaAltaPaciente", "diasEstancia", "uciDias"],
    "hospital treatment": [
        "tratamientoAntibiotico1", "diasAntibiotico1", "dosisAntibiotico1",
        "motivoAntibiotico1", "tratamientoAntibiotico2", "diasAntibiotico2",
        "dosisAntibiotico2", "motivoAntibiotico2", "tratamientoAntibiotico3",
        "diasAntibiotico3", "dosisAntibiotico3", "adherenciaNormativaSepar",
        "tratamientoAdecuado", "CorticoidesSistemicos", "horasPrimeraDosisCS", "CSTipo1",
        "CSDosis1", "CSDuracion1", "CSTipo2", "CSDosis2", "CSDuracion2", "CSTipo3", "CSDosis3",
        "CSDuracion3", "CorticoidesInhalados", "CITipo1", "CIDosis1", "CIDuracion1",
        "profilaxis", "TipoProfilaxis", "oxigenoterapia", "fio2TratamientoHospitalario",
        "vmniTratamientoHospitalario", "TipoAntiagregDia1", "DosisAntiagregDia1",
        "HoraAdminTtoDia1", "HoraObtencMuestraDia1", "TtoAntiagregDia5", "TipoAntiagregDia5",
        "DosisAntiagregDia5", "TipoAntiagregDia30", "DosisAntiagregDia30",
        "TtoAnticoagulanteDia1", "TipoAnticoagulDia1", "HoraAdminAnticoagDia1",
        "TtoAnticoagulanteDia5", "TipoAnticoagulDia5", "DosisAnticoagDia5",
        "TtoAnticoagulanteDia30", "TipoAnticoagulDia30", "DosisAnticoagDia30",
    ],
    "hospital course and follow-up": [
        "estabilidadClinica", "diaEstabilidadClinica", "diaTemperatura",
        "diaInsuficienciaRespiratoria", "diaTensionArterial", "diaFrecuenciaCardiaca",
        "diaFrecuenciaRespiratoria", "fracasoTerapeutico", "complicaciones",
        "complicacionesPulmonares", "complicacionesExtraPulmonares", "empiema",
        "cavitacionEvolucionHospitalaria", "distressRespiratorio", "derrameParaneumonico",
        "neumotoraxEvolucionHospitalaria", "drenajeQuirurgico",
        "shockSepticoEvolucionHospitalaria", "insuficienciaRenalAguda", "meningitis",
        "endocarditis", "siadh", "diarreaClostridiumMas", "diarreaClostridiumMenos",
        "arritmiaCardiaca", "tipoArritmia_A", "sindromeCoronarioAgudo",
        "insuficienciaCardiaca_A", "tipoInsuficienciaCardiaca_B", "accidenteCerebrovascular",
        "claudicacionIntermitente", "cid_A", "enfermedadTromboembolica", "otrasComplicaciones",
        "exitusIntrahospitalario", "necropsia", "exitusAntesTresDias", "otraCausaMuerte",
        "reingresoTreintaDias", "complicaciones30", "complicacionesPulmonares30",
        "complicacionesExtraPulmonares30", "empiema30", "cavitacion30",
        "derrameParaneumonico30", "neumotorax30", "drenajeQuirurgico30", "shockSeptico30",
        "insuficienciaRenalAguda30", "meningitis30", "endocarditis30", "siadh30",
        "diarreaClostridiumMas30", "diarreaClostridiumMenos30", "HTA30Dias",
        "arritmiaCardiaca30", "sindromeCoronarioAgudo30", "accidenteCerebrovascular30",
        "claudicacionIntermitente30", "cid30", "enfermedadTromboembolica30", "Diabetes30Dias",
        "mortalidadTreintaDias", "resolucionRadiologicaTreintaDias", "resolucionTotalParcial",
        "resolucionSintomasTreintaDias", "complicaciones90", "complicacionesExtraPulmonares90",
        "empiema90", "cavitacion90", "derrameParaneumonico90", "neumotorax90",
        "drenajeQuirurgico90", "shockSeptico90", "insuficienciaRenalAguda90", "meningitis90",
        "endocarditis90", "siadh90", "diarreaClostridiumMas90", "diarreaClostridiumMenos90",
        "HTA90Dias", "complicacionesCardiologicas90", "antecedentes",
        "sindromeCoronarioAgudo90", "accidenteCerebrovascular90",
        "claudicacionIntermitente90", "cid90", "enfermedadTromboembolica90",
        "mortalidadNoventaDias", "mortalidadAno", "causaMuerteAno", "hta",
        "diabetesComplicacionesPosterioresAno", "insuficienciaRenal", "HTAAño",
        "complicacionesCardiologicas", "arritmia", "cardiopatia", "insuficienciaCardiacaFecha",
        "tipoInsuficienciaCardiaca", "cerebrovascular", "claudicacion", "cid",
        "tromboembolico", "DMAño",
    ],
    "microbiology, aetiology and treatment failure": [
        "noInvasivaRealizadoGram", "noInvasivaRealizadoFrotis",
        "noInvasivaRealizadoHemocultivo", "noInvasivaRealizadoNeumococo",
        "noInvasivaRealizadoLegionella", "noInvasivaFechaGram", "noInvasivaFechaFrotis",
        "noInvasivaFechaHemocultivo", "noInvasivaFechaNeumococo", "noInvasivaFechaLegionella",
        "noInvasivaResultadoGram", "noInvasivaResultadoFrotis",
        "noInvasivaResultadoHemocultivo", "noInvasivaResultadoNeumococo",
        "noInvasivaResultadoLegionella", "noInvasivaGermenGram", "noInvasivaTipoVirus",
        "noInvasivaGermenHemocultivo", "invasivaRealizadoBal", "invasivaRealizadoLiquido",
        "invasivaRealizadoPuncion", "invasivaRealizadoCaterer", "invasivaFechaLiquido",
        "invasivaResultadoLiquido", "fechaControl1", "fechaControl2", "burnetti1", "burnetti2",
        "psittaci1", "psittaci2", "pneumoniae1", "pneumoniae2", "pneumophila1", "pneumophila2",
        "mycoplasma1", "mycoplasma2", "muestra1", "muestraFecha1", "muestraFecha2",
        "microorganismo1", "microorganismo2", "penicilina1", "ampicilina1", "amox1",
        "cefuroxima1", "ceftazidima1", "eritromicina1", "vancomicina1", "ciprofloxacino1",
        "amikacina1", "imipenem1", "otrosNombre1", "otrosNombre1_1", "otrosNombre2",
        "otrosNombre2_1", "otrosNombre3", "otrosNombre3_1", "diagnosticoEtiologico",
        "diagnosticoProbableNAC", "etiologiaProbable", "diagnosticoDefinitivoNAC",
        "etiologiaDefinitiva", "etiologiaMixta", "etiologiaViral", "etiologiaViralText",
        "etiologiaAtipica", "etiologiaAtipicaText", "diagnosticoNeumococo",
        "aislamientoNeumococo", "enfermedadInvasiva", "fechaFracaso", "tipoFracaso",
        "causaFracaso", "conductaFracaso", "fracaso", "tiempoFracaso",
        "frecuenciaCardiacaFracaso", "temperaturaFracaso", "tensionArterialMinFracaso",
        "tensionArterialMaxFracaso", "confusionFracaso", "leucocitosFracaso", "tipoInfiltrado",
    ],
    "outcomes": [
        "Muerte30", "Muerte.año", "ECV.año", "UCIingreso", "Card.Cerebrovasc.HOSP",
        "ComplicCV.fracaso", "Muerte4años", "FechaMuerte4años", "ECV4años", "TipoECV4años",
        "FechaECV4años",
    ],
}

# Free text that cannot be used without manual grouping
FREE_TEXT_COLUMNS = ["TipoValvulopatia"]

# Derived from miR146a excluding heterozygotes: its missing values mean "CT"
STRUCTURALLY_MISSING_DERIVED = ["CC.vs.TT"]

# Prior heart failure date: replaced by IngresosInsufCard, too sparse to convert
OTHER_DATE_COLUMNS = ["FechaInsufCard"]

ADMISSION_DATE = "fechaIngreso"
FLU_VACCINE = {"flag": "vacunaGripe", "month": "mesGripeFecha", "year": "anyGripeFecha"}
PNEUMOCOCCAL_DATE_COLUMNS = ["mesNeumococoFecha", "anyNeumococoFecha"]
# A flu vaccine given up to this many months before admission covers the current season
FLU_SEASON_MONTHS = 12

# "Not applicable" rules: when the parent is negative, each child gets the fill value.
# on_contradiction says what to do when the parent is negative but the child is
# filled in (for yes/no children, only when the child is "Sí"):
#   "trust_child": the detail proves the parent wrong, so the parent is set to "Sí".
#   "trust_parent": the detail is discarded (set to missing, then to the fill value).
#   "keep": both values are left untouched.
STRUCTURAL_RULES = [
    {"parent": "broncodilatadores", "children": {"tipoBronco": "ninguno", "dosisBronco": 0},
     "on_contradiction": "trust_child"},
    {"parent": "protectoresGastricos", "children": {"protones": "ninguno", "dosisPG": 0},
     "on_contradiction": "trust_child"},
    {"parent": "estatinas", "children": {"estatinasTipo": "ninguna", "dosisEstatinas": 0},
     "on_contradiction": "trust_child"},
    {"parent": "Diabetes mellitus, N (%)",
     "children": {"tratamientoInsulina": "no", "tratamientoADOs": "no"},
     "on_contradiction": "trust_child"},
    {"parent": "cardiopatiaIsquemica", "children": {"Stent": "no"},
     "on_contradiction": "keep"},
    {"parent": "expectoracion", "children": {"tipoExpectoracion": "sin expectoracion"},
     "on_contradiction": "trust_child"},
    {"parent": "vacunaNeumococo", "children": {"tipoVacuna": "ninguna"},
     "on_contradiction": "trust_parent"},
    {"parent": "Anticoagulacion",
     "children": {"AnticoagulacionTipo": "ninguno", "AnticoagulacionDosis": 0},
     "on_contradiction": "trust_child"},
    {"parent": "corticoidesInhalados_A", "children": {"CI1Tipo": "ninguno", "CI1Dosis": 0},
     "on_contradiction": "trust_child"},
    {"parent": "anticolinergico", "children": {"tipoAnticolinergico": "ninguno"},
     "on_contradiction": "trust_child"},
    {"parent": "tratamientoAntibioticoMesAnterior",
     "children": {"antibioticoTipo": "ninguno", "antibioticoDosis": 0,
                  "numeroDiasAntibiotico": 0},
     "on_contradiction": "trust_child"},
    {"parent": "cardiopatiaIsquemica", "children": {"tipocardiopatiaIsquemica": "ninguna"},
     "on_contradiction": "trust_child"},
    {"parent": "insuficienciaCardiaca_B", "children": {"IngresosInsufCard": 0},
     "on_contradiction": "trust_child"},
    {"parent": "enfermedadPulmonar", "children": {"enfermedadPulmonarTipo": "ninguna"},
     "on_contradiction": "trust_child"},
    {"parent": "derramePleuralRadiologia", "children": {"tipoDerrameRadiologia": "sin derrame"},
     "on_contradiction": "trust_child"},
]

# Children that are often empty although the parent is positive: imputing them
# would guess the detail for many patients, so they get an explicit category
UNKNOWN_WHEN_PARENT_POSITIVE = {"enfermedadPulmonarTipo": "desconocida"}

# Smoking: pack-years and years since quitting are merged into one variable each
SMOKING = {"status": "tabaco", "current_pack_years": "tabacoSi",
           "former_pack_years": "exPaqAno", "years_since_quitting": "tabacoEx"}

# Obesity categories; an empty ObesidadTipo is derived from the BMI when it is known
OBESITY_CATEGORIES = ["normopeso", "sobrepeso", "obesidad tipo i", "obesidad tipo ii",
                      "obesidad tipo iii"]
BMI_BINS = [0, 25, 30, 35, 40, np.inf]

# Tests ordered at the clinician's discretion: a missing value is informative
TEST_NOT_DONE_INDICATORS = {
    "no_gasometria": ["phGasometria", "pco2Gasometria", "po2Gasometria",
                      "hco3Gasometria", "ebGasometria"],
    "no_lactato": ["Lactato"],
    "no_proBNP": ["proBNPDia1"],
    "no_ldh": ["ldhDia1"],
    "no_got": ["gotDia1"],
    "no_gpt": ["gptDia1"],
}
NOT_EVALUATED_FILL = {"FEVI": "no evaluada"}

# Spelling variants left after lower-casing and removing accents
CATEGORY_FIXES = {"protones": {"pantoprazo": "pantoprazol"}}

# Coded 1/2 in the source; recoded to 0/1 (confirm which value is male)
GENDER = "Gender (male/female) (N)"

# Right-skewed lab values (clinical criterion)
LOG_TRANSFORM_COLUMNS = [
    "pcrDia1", "procalcitoninaDia1", "proBNPDia1", "troponinasDia1", "ldhDia1", "cpkDia1",
    "gotDia1", "gptDia1", "creatininaDia1", "bunDia1", "glucosaDia1", "leucocitosDia1",
    "EosinofilosDia1", "Lactato", "cfDNA",
]

# English names for the Table-1 style columns; the rest are only sanitised
RENAME_MAP = {
    GENDER: "gender",
    "Assistance, N (%)": "assistance",
    "Obesity, N (%)": "obesity",
    "Chronic heart disease, N (%)": "chronic_heart_disease",
    "Dyslipidaemia, N (%)": "dyslipidaemia",
    "Diabetes mellitus, N (%)": "diabetes",
    "Arterial hypertension, N (%)": "hypertension",
    "Charlson Comorbidity Index (CCI) ≥3, N (%)": "charlson_ge3",
    "COPD, N (%)": "copd",
    "Sepsis, N (% )": "sepsis",
    TARGET: "fgf23",
}

# Integer-valued columns with at most this many levels are rounded after imputation
MAX_DISCRETE_LEVELS = 10


def normalise_text(value):
    """Lower-case, strip and remove accents so that 'Sí', 'si' and 'SI' compare equal."""
    if pd.isna(value):
        return value
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", text).strip().lower()


def to_binary(series):
    """Map yes/no answers coded as text or 0/1 to 1.0/0.0, keeping NaN."""
    mapping = {"si": 1.0, "yes": 1.0, "1": 1.0, "1.0": 1.0,
               "no": 0.0, "0": 0.0, "0.0": 0.0}
    return series.map(normalise_text).map(mapping)


def is_yes_no(series):
    """True if every non-missing value of `series` is a recognisable yes/no answer."""
    values = series.dropna()
    return len(values) > 0 and to_binary(values).notna().all()


def is_text(series):
    return not pd.api.types.is_numeric_dtype(series)


class ColumnLog:
    """Record which columns each step removes or creates, and why."""

    def __init__(self):
        self.records = []

    def add(self, step, column, action, reason):
        self.records.append({"step": step, "column": column, "action": action,
                             "reason": reason})

    def drop(self, df, columns, step, reason):
        """Drop the given columns that exist in `df`, logging each one."""
        present = [c for c in columns if c in df.columns]
        for column in present:
            self.add(step, column, "dropped", reason)
        return df.drop(columns=present)

    def to_frame(self):
        return pd.DataFrame(self.records)


def to_float(series):
    """Convert to float, accepting a comma as decimal separator."""
    return series.map(lambda v: v.replace(",", ".") if isinstance(v, str) else v).astype(float)


def round_decimal_hours(series):
    """Round hours recorded with decimals to whole hours.

    Decimal part below 0.3 is rounded down; from 0.3 to below 0.6, and exactly
    0.75, it is rounded up. Any other decimal part is unexpected and raises an
    error so that it can be reviewed. The decimal part is rounded to two digits
    first, so that 2.3 (stored as 2.2999...) is treated as .30.
    """
    hours = to_float(series)
    decimal = (hours - np.floor(hours)).round(2)
    unexpected = hours.notna() & (decimal >= 0.6) & (decimal != 0.75)
    if unexpected.any():
        raise ValueError(f"Unexpected decimal hours in {series.name}: "
                         f"{hours[unexpected].tolist()}")
    rounded = np.where(decimal < 0.3, np.floor(hours), np.floor(hours) + 1)
    return pd.Series(rounded, index=series.index).where(hours.notna())


def apply_to_non_integers(series, function):
    """Apply `function` only to the non-integer values of `series`."""
    values = to_float(series)
    non_integer = values.notna() & (values != values.round())
    return values.mask(non_integer, values[non_integer].map(function))


def fix_decimal_errors(df):
    """Correct values whose decimals are data-entry or unit errors."""
    df = df.copy()
    df["leucocitosDiaAlta"] = df["leucocitosDiaAlta"].replace(9.5, 9500)
    df["gotDia1"] = to_float(df["gotDia1"]).round()
    df["leucocitosDia5"] = apply_to_non_integers(df["leucocitosDia5"],
                                                 lambda v: round(v * 1000))
    df["exPaqAno"] = to_float(df["exPaqAno"]).round()
    df["tabacoEx"] = to_float(df["tabacoEx"]).round()
    df["naDia1"] = apply_to_non_integers(df["naDia1"], lambda v: round(v * 10))
    df["CI1Dosis"] = df["CI1Dosis"].replace(0.25, 250)
    # A decimal dose here is probably a unit error (mg/g): treated as missing
    for column in ["DosisAnticoagDia5", "dosisBronco", "ACDosis", "CSDosis1"]:
        df[column] = apply_to_non_integers(df[column], lambda v: np.nan)
    df["CODosis"] = to_float(df["CODosis"]).round()
    return df


def merge_mental_status(df):
    """Logical OR of EstadoMental and conciencia: 1 if either is 1, 0 if both are 0."""
    df = df.copy()
    first, second = (to_binary(df[c]) for c in MENTAL_STATUS_COLUMNS)
    merged = pd.Series(np.nan, index=df.index)
    merged[(first == 0) & (second == 0)] = 0
    merged[(first == 1) | (second == 1)] = 1
    df[MENTAL_STATUS_MERGED] = merged
    return df


def convert_numeric_columns(df, reference_rows=None, log=None):
    """Convert text columns whose values are all numbers to float.

    A column that contained "no data" tokens in the export is read as text even
    if the rest of its values are numbers; once the tokens are replaced by NaN
    it must become numeric again, otherwise it would be treated as categorical.
    A comma is accepted as decimal separator.

    With `reference_rows` (a boolean mask), only those rows decide whether a
    column is numeric; non-numeric values in the other rows of a converted
    column become missing and are recorded in `log`. This keeps the column
    types of the labelled rows when the unlabelled ones are kept.
    """
    df = df.copy()
    if reference_rows is None:
        reference_rows = pd.Series(True, index=df.index)
    for column in df.columns:
        if not is_text(df[column]):
            continue
        values = df[column].map(lambda v: v.replace(",", ".") if isinstance(v, str) else v)
        numeric = pd.to_numeric(values, errors="coerce")
        reference = reference_rows.to_numpy()
        if numeric[reference].notna().sum() != df.loc[reference, column].notna().sum():
            continue
        coerced = int((numeric.isna() & df[column].notna()).sum())
        if coerced and log is not None:
            log.add("initial cleaning", column, "coerced",
                    f"{coerced} non-numeric values in unlabelled rows set to missing")
        df[column] = numeric
    return df


def initial_cleaning(raw, keep_unlabelled=False):
    """Clean the raw export before the deterministic stage.

    Returns the cleaned dataframe and the
    column log of the columns it drops or creates. With `keep_unlabelled`, rows
    without FGF-23 are kept after the labelled ones (see `select_rows`), and the
    missing-value filter and the final choice of numeric columns are computed on
    the labelled rows only.
    """
    log = ColumnLog()
    df = convert_numeric_columns(raw.replace(NULL_TOKENS, np.nan))
    df = select_rows(df, keep_unlabelled)

    for column in HOUR_COLUMNS:
        df[column] = round_decimal_hours(df[column])
    for column in CODE_2_IS_ERROR:
        df[column] = df[column].replace(2, np.nan)
    for column, fixes in VALUE_FIXES.items():
        df[column] = df[column].replace(fixes)
    df = fix_decimal_errors(df)

    missing_share = df[df[TARGET].notna()].isna().mean()
    df = log.drop(df, missing_share[missing_share > INITIAL_MISSING_THRESHOLD].index,
                  "initial cleaning", f"more than {INITIAL_MISSING_THRESHOLD:.0%} missing")

    df = merge_mental_status(df)
    log.add("initial cleaning", MENTAL_STATUS_MERGED, "created",
            " OR ".join(MENTAL_STATUS_COLUMNS))
    df = log.drop(df, CORRELATED_COLUMNS_TO_DROP, "initial cleaning",
                  "high correlation, marked by the clinician")
    # Some corrections above (e.g. replacing codes) can leave numbers stored as text
    df = convert_numeric_columns(df, reference_rows=df[TARGET].notna(), log=log)
    return df, log.to_frame()


def check_schema(df):
    """Return the configured columns that are missing from `df`."""
    configured = set(ID_AND_ARTIFACT_COLUMNS + FREE_TEXT_COLUMNS + OTHER_DATE_COLUMNS
                     + STRUCTURALLY_MISSING_DERIVED + PNEUMOCOCCAL_DATE_COLUMNS
                     + [ADMISSION_DATE, GENDER, TARGET] + list(FLU_VACCINE.values())
                     + list(SMOKING.values()) + list(NOT_EVALUATED_FILL)
                     + sum(LEAKAGE_COLUMNS.values(), [])
                     + sum(TEST_NOT_DONE_INDICATORS.values(), []))
    for rule in STRUCTURAL_RULES:
        configured |= {rule["parent"], *rule["children"]}
    return sorted(configured - set(df.columns))


def drop_rows_without_target(df):
    """Coerce the target to numeric and remove rows where it is missing."""
    df = df.copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    return df[df[TARGET].notna()].reset_index(drop=True)


def select_rows(df, keep_unlabelled=False):
    """Coerce the target to numeric and drop, or move to the end, the rows without it.

    With `keep_unlabelled` the labelled rows come first, in their original order,
    so their positions are the same as with `drop_rows_without_target`.
    """
    if not keep_unlabelled:
        return drop_rows_without_target(df)
    df = df.copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    labelled = df[TARGET].notna()
    return pd.concat([df[labelled], df[~labelled]]).reset_index(drop=True)


def add_admission_season(df, log):
    """Encode the admission month cyclically (pneumonia is seasonal) and drop the date."""
    df = df.copy()
    month = pd.to_datetime(df[ADMISSION_DATE]).dt.month
    df["admission_month_sin"] = np.sin(2 * np.pi * month / 12)
    df["admission_month_cos"] = np.cos(2 * np.pi * month / 12)
    log.add("dates", "admission_month_sin/cos", "created", f"month of {ADMISSION_DATE}")
    return df


def add_flu_vaccine_status(df, log):
    """Summarise flu vaccination as not vaccinated / current season / earlier season.

    A date with the flag set to "No" is discarded (the flag is trusted). A
    vaccination dated after admission is treated as an unknown date.
    """
    df = df.copy()
    vaccinated = to_binary(df[FLU_VACCINE["flag"]])
    vaccine_date = pd.to_datetime(
        {"year": df[FLU_VACCINE["year"]], "month": df[FLU_VACCINE["month"]], "day": 1},
        errors="coerce")
    admission = pd.to_datetime(df[ADMISSION_DATE])
    months_since = (admission.dt.year - vaccine_date.dt.year) * 12 + \
        (admission.dt.month - vaccine_date.dt.month)

    status = pd.Series(np.nan, index=df.index, dtype=object)
    status[vaccinated == 0] = "no vacunado"
    known = (vaccinated == 1) & months_since.between(0, FLU_SEASON_MONTHS)
    status[known] = "temporada actual"
    status[(vaccinated == 1) & (months_since > FLU_SEASON_MONTHS)] = "temporada anterior"
    df["flu_vaccine_status"] = status
    log.add("dates", "flu_vaccine_status", "created",
            "vacunaGripe + vaccination date; missing if vaccinated with unknown date")
    return df


def build_smoking_variables(df, log):
    """Merge pack-years of current and former smokers and fill never-smokers with 0."""
    df = df.copy()
    status = df[SMOKING["status"]].map(normalise_text)
    current = to_float(df[SMOKING["current_pack_years"]])
    former = to_float(df[SMOKING["former_pack_years"]])
    pack_years = pd.Series(np.nan, index=df.index)
    pack_years[status == "si"] = current[status == "si"]
    pack_years[status == "exfumador"] = former[status == "exfumador"]
    pack_years[status == "no"] = 0
    df["pack_years"] = pack_years

    years_quit = to_float(df[SMOKING["years_since_quitting"]]).where(status == "exfumador")
    df["years_since_quitting"] = years_quit.mask(status.isin(["no", "si"]), 0)

    log.add("structural", "pack_years", "created",
            "tabacoSi (current) / exPaqAno (former) / 0 (never)")
    log.add("structural", "years_since_quitting", "created", "tabacoEx, 0 if not a former smoker")
    return log.drop(df, [SMOKING["current_pack_years"], SMOKING["former_pack_years"],
                         SMOKING["years_since_quitting"]],
                    "structural", "merged into pack_years / years_since_quitting")


def apply_structural_rules(df, log):
    """Fill "not applicable" missing values and resolve parent/child contradictions.

    Returns the updated dataframe and a per-rule report. Missing children whose
    parent is positive stay missing and are imputed later, except those listed in
    UNKNOWN_WHEN_PARENT_POSITIVE, which get an explicit "unknown" category.
    """
    df = df.copy()
    report = []
    for rule in STRUCTURAL_RULES:
        parent = rule["parent"]
        if parent not in df.columns:
            continue
        for child, fill_value in rule["children"].items():
            if child not in df.columns:
                continue
            parent_bin = to_binary(df[parent])
            if is_yes_no(df[child]):
                contradiction = (parent_bin == 0) & (to_binary(df[child]) == 1)
            else:
                contradiction = (parent_bin == 0) & df[child].notna()

            action = rule["on_contradiction"] if contradiction.any() else "none"
            if action == "trust_child":
                df.loc[contradiction, parent] = 1 if pd.api.types.is_numeric_dtype(
                    df[parent]) else "Sí"
            elif action == "trust_parent":
                df.loc[contradiction, child] = np.nan

            parent_bin = to_binary(df[parent])
            fill_mask = (parent_bin == 0) & df[child].isna()
            if is_text(df[child]):
                df[child] = df[child].astype(object)
            df.loc[fill_mask, child] = fill_value
            log.add("structural", child, "filled",
                    f"'{fill_value}' when {parent} is negative")

            unknown_mask = (parent_bin == 1) & df[child].isna()
            if child in UNKNOWN_WHEN_PARENT_POSITIVE:
                df.loc[unknown_mask, child] = UNKNOWN_WHEN_PARENT_POSITIVE[child]
                log.add("structural", child, "filled",
                        f"'{UNKNOWN_WHEN_PARENT_POSITIVE[child]}' when {parent} is positive")

            report.append({
                "parent": parent, "child": child,
                "contradictions": int(contradiction.sum()), "resolution": action,
                "filled_not_applicable": int(fill_mask.sum()),
                "filled_unknown": int(unknown_mask.sum())
                if child in UNKNOWN_WHEN_PARENT_POSITIVE else 0,
                "still_missing": int(df[child].isna().sum()),
            })
    return df, pd.DataFrame(report)


def add_obesity_category(df, log):
    """Obesity category: recorded value, else derived from the BMI, else missing.

    The BMI is also kept as a continuous variable.
    """
    df = df.copy()
    df["bmi"] = df["peso"] / df["talla"] ** 2
    # "Obesidad Tipo I (30-34.9)" -> "obesidad tipo i"
    recorded = df["ObesidadTipo"].map(normalise_text).str.replace(r"\s*\(.*\)", "", regex=True)
    from_bmi = pd.cut(df["bmi"], bins=BMI_BINS, labels=OBESITY_CATEGORIES, right=False)
    df["obesity_category"] = recorded.astype(object).fillna(from_bmi.astype(object))
    log.add("structural", "bmi", "created", "peso / talla^2")
    log.add("structural", "obesity_category", "created",
            "ObesidadTipo, else BMI category; missing if neither is known")
    return log.drop(df, ["ObesidadTipo"], "structural", "replaced by obesity_category")


def add_test_not_done_indicators(df, log):
    """Flag tests that were not ordered; the values themselves are imputed later."""
    df = df.copy()
    for indicator, columns in TEST_NOT_DONE_INDICATORS.items():
        present = [c for c in columns if c in df.columns]
        if present:
            df[indicator] = df[present].isna().all(axis=1).astype(int)
            log.add("informative missing", indicator, "created",
                    f"1 if {', '.join(present)} not measured")
    for column, fill_value in NOT_EVALUATED_FILL.items():
        if column in df.columns:
            df[column] = df[column].astype(object).fillna(fill_value)
            log.add("informative missing", column, "filled", f"'{fill_value}' when missing")
    return df


def normalise_categories(df):
    """Normalise text values and fix known spelling variants."""
    df = df.copy()
    for column in df.columns:
        if column != TARGET and is_text(df[column]):
            df[column] = df[column].map(normalise_text).astype(object)
    for column, fixes in CATEGORY_FIXES.items():
        if column in df.columns:
            df[column] = df[column].replace(fixes)
    return df


def encode_binary(df, log):
    """Encode yes/no columns and gender as 0/1.

    The remaining categorical columns stay as text and are one-hot encoded in
    the fitted stage; no ordinal encoding is used.
    """
    df = df.copy()
    for column in df.columns:
        if is_text(df[column]) and is_yes_no(df[column]):
            df[column] = to_binary(df[column])
    if GENDER in df.columns:
        df[GENDER] = df[GENDER] - df[GENDER].min()
        log.add("encoding", GENDER, "recoded", "1/2 -> 0/1")
    return df


def log_transform(df, log):
    """Apply log1p to right-skewed lab values, renaming them with a log_ prefix."""
    present = [c for c in LOG_TRANSFORM_COLUMNS if c in df.columns]
    for column in present:
        log.add("scaling", f"log_{column}", "created", f"log1p({column})")
    logged = np.log1p(df[present]).add_prefix("log_")
    return pd.concat([df.drop(columns=present), logged], axis=1)


def drop_uninformative(df, log, missing_threshold=MISSING_THRESHOLD):
    """Drop constant columns and columns with too many missing values.

    Both are judged on the labelled rows only, so keeping the unlabelled rows
    does not change which columns are dropped.
    """
    labelled = df[df[TARGET].notna()]
    features = df.columns.drop(TARGET)
    constant = [c for c in features if labelled[c].nunique(dropna=True) <= 1]
    df = log.drop(df, constant, "filters", "constant")
    features = df.columns.drop(TARGET)
    missing_share = labelled[features].isna().mean()
    too_sparse = missing_share[missing_share > missing_threshold].index.tolist()
    return log.drop(df, too_sparse, "filters",
                    f"more than {missing_threshold:.0%} missing")


def sanitise_name(name):
    """ASCII, underscores instead of symbols, no repeated or trailing underscores."""
    name = RENAME_MAP.get(name, name)
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"_+", "_", re.sub(r"[^0-9A-Za-z]", "_", name)).strip("_")


def preprocess(raw, missing_threshold=MISSING_THRESHOLD, keep_unlabelled=False):
    """Run the deterministic stage. Returns the dataframe, the column log and the rule report.

    With `keep_unlabelled`, rows without FGF-23 are kept after the labelled ones
    (see `select_rows`); use `preprocess_with_unlabelled`, which checks that this
    leaves the labelled rows unchanged.
    """
    log = ColumnLog()
    df = select_rows(raw, keep_unlabelled)

    df = log.drop(df, ID_AND_ARTIFACT_COLUMNS, "identifiers", "identifier or artifact")
    for group, columns in LEAKAGE_COLUMNS.items():
        df = log.drop(df, columns, "leakage", group)

    df = add_admission_season(df, log)
    df = add_flu_vaccine_status(df, log)
    df = log.drop(df, [ADMISSION_DATE, *PNEUMOCOCCAL_DATE_COLUMNS, *OTHER_DATE_COLUMNS,
                       FLU_VACCINE["month"], FLU_VACCINE["year"]],
                  "dates", "converted or too sparse")

    df = build_smoking_variables(df, log)
    df, rule_report = apply_structural_rules(df, log)
    df = add_obesity_category(df, log)
    df = add_test_not_done_indicators(df, log)
    df = log.drop(df, FREE_TEXT_COLUMNS, "free text", "free text")
    df = log.drop(df, STRUCTURALLY_MISSING_DERIVED, "derived",
                  "missing by construction; information kept in miR146a")

    df = normalise_categories(df)
    df = encode_binary(df, log)
    df = log_transform(df, log)
    df = drop_uninformative(df, log, missing_threshold)

    df = df.rename(columns=sanitise_name).copy()
    return df, log.to_frame(), rule_report


def preprocess_with_unlabelled(raw, missing_threshold=MISSING_THRESHOLD):
    """Deterministic stage of the rows without FGF-23, with the columns of the labelled ones.

    Returns (labelled, unlabelled): `labelled` is exactly `preprocess(raw)[0]`
    and `unlabelled` has the same columns, with a missing target. `raw` must
    still contain the unlabelled rows (`initial_cleaning(..., keep_unlabelled=True)`
    for the raw export).

    Most steps work row by row, but a few look at a whole column (e.g. which
    columns are yes/no or numeric), so adding rows could change how a column is
    encoded. This is checked: an error lists the affected columns.
    """
    labelled, _, _ = preprocess(raw, missing_threshold)
    full, _, _ = preprocess(raw, missing_threshold, keep_unlabelled=True)
    if list(full.columns) != list(labelled.columns):
        raise ValueError("keeping the unlabelled rows changes the columns: "
                         f"{sorted(set(full.columns) ^ set(labelled.columns))}")
    head = full.iloc[:len(labelled)]
    changed = [c for c in labelled.columns
               if is_text(head[c]) != is_text(labelled[c])
               or not head[c].astype(object).equals(labelled[c].astype(object))]
    if changed:
        raise ValueError("keeping the unlabelled rows changes how these columns are "
                         f"encoded in the labelled rows: {changed}")
    return labelled, full.iloc[len(labelled):].reset_index(drop=True)


def mask_unseen_categories(X_new, X_reference):
    """Set to missing the categories of `X_new` that never appear in `X_reference`.

    The one-hot columns are those of the labelled rows, so an unlabelled patient
    with a new category has no column for it; leaving it missing lets the
    imputer assign one of the known categories. Returns the masked table and
    the number of masked values per column.
    """
    X_new = X_new.copy()
    _, nominal = split_feature_types(X_reference)
    masked = {}
    for column in nominal:
        unseen = X_new[column].notna() & ~X_new[column].isin(X_reference[column].dropna())
        if unseen.any():
            X_new.loc[unseen, column] = np.nan
            masked[column] = int(unseen.sum())
    return X_new, pd.Series(masked, dtype=int)


# Comparison symbols in category labels (e.g. ">= 0.1955"), spelled out in dummy names
COMPARISON_WORDS = {">=": "ge", "<=": "le", ">": "gt", "<": "lt"}


def dummy_names(column, categories):
    """Readable, unique one-hot column names for the categories of `column`."""
    names = []
    for category in categories:
        label = str(category)
        for symbol, word in COMPARISON_WORDS.items():
            label = label.replace(symbol, f" {word} ")
        name = f"{column}_{sanitise_name(label)}"
        names.append(name if name not in names else f"{name}_{len(names)}")
    return names


class OneHotKNNImputer(TransformerMixin, BaseEstimator):
    """One-hot encode nominal columns and impute every column jointly with KNN.

    * Nominal columns are one-hot encoded keeping the missing values: a patient
      with an unknown category gets NaN in all the dummies of that variable.
    * Every column is imputed with KNN, so the neighbours of a patient are found
      using every variable, including the categorical ones. The neighbours are
      the `n_neighbors` training patients closest under `metric`:
      "nan_euclidean" (Euclidean distance on standardised columns, ignoring
      missing coordinates, as sklearn's KNNImputer) or "gower" (Gower distance
      averaged over the variables observed in both patients, so every original
      variable has the same weight however many one-hot columns it has).
    * Observed values are returned unchanged. Imputed dummies are snapped to the
      category with the highest imputed value, and imputed discrete columns
      (binary, scores, counts) are rounded and clipped to their observed range.
    * `excluded_categories` maps a nominal column to (parent, category): when the
      parent is 1, that category cannot be imputed (e.g. tipoBronco "ninguno"
      for a patient who takes bronchodilators).
    * `positive_medians` maps a numeric column to its parent: when the parent is
      1, a missing value is imputed with the median among training patients
      with parent 1 (e.g. the dose of a drug the patient takes).
    * Variables with two categories keep a single dummy column.

    The output is on the original scale (dummies as 0/1); scaling is left to
    the next pipeline step.
    """

    def __init__(self, categories, excluded_categories=None, positive_medians=None,
                 n_neighbors=5, max_discrete_levels=MAX_DISCRETE_LEVELS,
                 metric="nan_euclidean"):
        self.categories = categories
        self.excluded_categories = excluded_categories
        self.positive_medians = positive_medians
        self.n_neighbors = n_neighbors
        self.max_discrete_levels = max_discrete_levels
        self.metric = metric

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("OneHotKNNImputer expects a pandas DataFrame")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.numeric_ = [c for c in X.columns if c not in self.categories]

        encoded = self._encode(X)
        values = encoded.to_numpy()
        self.mean_ = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)
        self.min_ = np.nan_to_num(np.nanmin(values, axis=0))
        self.max_ = np.nan_to_num(np.nanmax(values, axis=0))
        self.discrete_ = np.array(
            [c in self.numeric_ and self._is_discrete(encoded[c]) for c in encoded.columns])
        if self.metric == "nan_euclidean":
            self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors, keep_empty_features=True)
            self.imputer_.fit((values - self.mean_) / self.scale_)
        elif self.metric == "gower":
            self._fit_gower(encoded)
        else:
            raise ValueError(f"unknown metric '{self.metric}'")

        self.medians_ = {
            column: X.loc[X[parent] == 1, column].median()
            for column, parent in (self.positive_medians or {}).items()}

        self.encoded_columns_ = list(encoded.columns)
        dropped = [dummy_names(c, cats)[0] for c, cats in self.categories.items()
                   if len(cats) == 2]
        self.feature_names_out_ = np.asarray(
            [c for c in self.encoded_columns_ if c not in dropped], dtype=object)
        return self

    def transform(self, X):
        encoded = self._encode(X)
        observed = encoded.notna().to_numpy()
        if self.metric == "gower":
            imputed = self._gower_impute(encoded.to_numpy())
        else:
            scaled = (encoded.to_numpy() - self.mean_) / self.scale_
            imputed = self.imputer_.transform(scaled) * self.scale_ + self.mean_
        imputed[:, self.discrete_] = np.clip(np.round(imputed[:, self.discrete_]),
                                             self.min_[self.discrete_],
                                             self.max_[self.discrete_])
        imputed = np.where(observed, encoded.to_numpy(), imputed)
        result = pd.DataFrame(imputed, columns=self.encoded_columns_, index=X.index)

        excluded_categories = self.excluded_categories or {}
        for column, cats in self.categories.items():
            was_missing = X[column].isna().to_numpy()
            if not was_missing.any():
                continue
            dummies = dummy_names(column, cats)
            scores = result.loc[was_missing, dummies].to_numpy(copy=True)
            if column in excluded_categories:
                parent, category = excluded_categories[column]
                if category in cats:
                    parent_positive = (X.loc[was_missing, parent] == 1).to_numpy()
                    scores[parent_positive, cats.index(category)] = -np.inf
            result.loc[was_missing, dummies] = np.eye(len(cats))[scores.argmax(axis=1)]

        for column, parent in (self.positive_medians or {}).items():
            fill = X[column].isna() & (X[parent] == 1)
            result.loc[fill, column] = self.medians_[column]
        return result[self.feature_names_out_].to_numpy()

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def _encode(self, X):
        """Numeric columns as float plus one dummy per category (NaN if unknown)."""
        parts = [X[self.numeric_].astype(float)]
        for column, cats in self.categories.items():
            missing = X[column].isna()
            dummies = pd.DataFrame(
                {name: (X[column] == k).astype(float)
                 for name, k in zip(dummy_names(column, cats), cats)},
                index=X.index)
            dummies[missing] = np.nan
            parts.append(dummies)
        return pd.concat(parts, axis=1)

    def _fit_gower(self, encoded):
        """Store the training rows and the per-column Gower weights.

        A numeric column contributes |x - y| / range. The dummies of a nominal
        variable contribute half of that each (two patients with different
        categories differ in two dummies), so every variable contributes a
        dissimilarity in [0, 1]. `gower_counts_` makes the dummies of a variable
        count as one variable when averaging over the shared variables.
        """
        values = encoded.to_numpy()
        group_size = pd.Series(1, index=encoded.columns, dtype=float)
        for column, cats in self.categories.items():
            group_size[dummy_names(column, cats)] = len(cats)
        share = np.where(group_size > 1, 0.5, 1.0)
        value_range = self.max_ - self.min_
        # Constant columns carry no information and get no weight
        with np.errstate(divide="ignore", invalid="ignore"):
            self.gower_weights_ = np.where(value_range > 0, share / value_range, 0.0)
        self.gower_counts_ = 1.0 / group_size.to_numpy()
        self.train_values_ = values

    def gower_distances(self, values):
        """Gower distance from each row of `values` (encoded) to each training row.

        Variables missing in either patient are left out and the dissimilarity
        is averaged over the rest; pairs with no shared variable get infinity.
        """
        train = self.train_values_
        total = np.zeros((len(values), len(train)))
        shared = np.zeros_like(total)
        for j in range(values.shape[1]):
            both = ~np.isnan(values[:, j])[:, None] & ~np.isnan(train[:, j])[None, :]
            diff = np.abs(values[:, j][:, None] - train[:, j][None, :])
            total += self.gower_weights_[j] * np.where(both, diff, 0.0)
            shared += self.gower_counts_[j] * both
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(shared > 0, total / shared, np.inf)

    def _gower_impute(self, values):
        """Impute each missing cell with the mean of its nearest training donors.

        As in KNNImputer, the donors of a cell are the `n_neighbors` closest
        training patients with that column observed; a column never observed in
        training is imputed with its training mean.
        """
        imputed = values.copy()
        missing = np.isnan(values)
        rows_to_impute = missing.any(axis=1)
        if not rows_to_impute.any():
            return imputed
        distances = np.full((len(values), len(self.train_values_)), np.inf)
        distances[rows_to_impute] = self.gower_distances(values[rows_to_impute])
        for j in np.flatnonzero(missing.any(axis=0)):
            rows = np.flatnonzero(missing[:, j])
            donors = np.flatnonzero(~np.isnan(self.train_values_[:, j]))
            if len(donors) == 0:
                imputed[rows, j] = self.mean_[j]
                continue
            k = min(self.n_neighbors, len(donors))
            candidate = distances[np.ix_(rows, donors)]
            nearest = np.argsort(candidate, axis=1, kind="stable")[:, :k]
            imputed[rows, j] = self.train_values_[donors[nearest], j].mean(axis=1)
        return imputed

    def _is_discrete(self, series):
        values = series.dropna()
        return bool(values.apply(float.is_integer).all()
                    and values.nunique() <= self.max_discrete_levels)


def split_feature_types(X):
    """Return (numeric, nominal) column lists of the preprocessed feature matrix."""
    nominal = [c for c in X.columns if is_text(X[c])]
    numeric = [c for c in X.columns if c not in nominal]
    return numeric, nominal


def imputation_constraints(X):
    """Derive the imputation constraints from the "not applicable" rules.

    Returns (excluded_categories, positive_medians) for OneHotKNNImputer, using
    the preprocessed (sanitised) column names present in `X`.
    """
    excluded_categories, positive_medians = {}, {}
    for rule in STRUCTURAL_RULES:
        parent = sanitise_name(rule["parent"])
        for child, fill_value in rule["children"].items():
            child = sanitise_name(child)
            if parent not in X or child not in X:
                continue
            if is_text(X[child]):
                excluded_categories[child] = (parent, normalise_text(fill_value))
            elif fill_value == 0:
                positive_medians[child] = parent
    flu_parent = sanitise_name(FLU_VACCINE["flag"])
    if "flu_vaccine_status" in X and flu_parent in X:
        excluded_categories["flu_vaccine_status"] = (flu_parent, "no vacunado")
    return excluded_categories, positive_medians


def make_stratified_folds(y, n_splits=5, n_repeats=3, n_bins=5, random_state=0):
    """Repeated K-fold partitions stratified by quantiles of log(FGF-23).

    The continuous target is grouped into `n_bins` quantile bins so that every
    fold gets low, medium and high values in similar proportions. Returns one
    row per patient and repetition with the fold in which the patient is in the
    test set; `row_id` is the row position in the preprocessed dataset.
    """
    bins = pd.qcut(np.log(y), q=n_bins, labels=False)
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                       random_state=random_state)
    assignments = []
    for split, (_, test_rows) in enumerate(splitter.split(np.zeros(len(y)), bins)):
        repeat, fold = divmod(split, n_splits)
        assignments.append(pd.DataFrame({"row_id": test_rows, "repeat": repeat,
                                         "fold": fold}))
    return pd.concat(assignments).sort_values(["repeat", "row_id"]).reset_index(drop=True)



def build_imputation_pipeline(X, X_train, n_neighbors=5, metric="nan_euclidean"):
    """Build the fitted stage: one-hot encoding, joint KNN imputation and scaling.

    Fit it only on training data (e.g. inside cross-validation). The one-hot
    categories are taken from `X` (the whole dataset) so that every fold
    produces the same columns even if a rare category is absent from it. This
    uses only the category names, not the target or any distribution.
    `metric` selects how the KNN neighbours are found (see OneHotKNNImputer).
    """
    _, nominal = split_feature_types(X)
    categories = {c: sorted(X[c].dropna().unique()) for c in nominal}
    excluded_categories, positive_medians = imputation_constraints(X_train)
    pipeline = Pipeline([
        ("impute_encode", OneHotKNNImputer(categories, excluded_categories, positive_medians,
                                           n_neighbors=n_neighbors, metric=metric)),
        ("scale", StandardScaler()),
    ])
    return pipeline.set_output(transform="pandas")


# Thresholds used to flag columns whose distribution changes with the imputation.
# |SMD| > 0.1 is the usual balance criterion; a variance ratio outside [0.8, 1.25]
# and a total variation distance above 0.05 are comparably mild changes.
MAX_ABS_SMD = 0.1
VARIANCE_RATIO_RANGE = (0.8, 1.25)
MAX_TVD = 0.05


def impute_original_scale(pipeline, X):
    """Impute `X` with a fitted pipeline and return it on the original scale.

    Runs only the imputation step of `build_imputation_pipeline` (no scaling)
    and decodes the one-hot columns back to their category, so the result has
    the same columns as `X` and can be compared with it value by value.
    """
    imputer = pipeline.named_steps["impute_encode"]
    encoded = pd.DataFrame(imputer.transform(X), columns=imputer.feature_names_out_,
                           index=X.index)
    result = encoded[imputer.numeric_].copy()
    for column, cats in imputer.categories.items():
        dummies = dummy_names(column, cats)
        if len(cats) == 2:
            # Two-category variables keep only the dummy of the second category
            result[column] = np.where(encoded[dummies[1]] == 1, cats[1], cats[0])
        else:
            chosen = encoded[dummies].to_numpy().argmax(axis=1)
            result[column] = np.asarray(cats, dtype=object)[chosen]
    return result[X.columns]


def _category_distance(a, b):
    """Total variation distance between the category frequencies of two series."""
    p, q = a.value_counts(normalize=True), b.value_counts(normalize=True)
    return 0.5 * p.sub(q, fill_value=0).abs().sum()


def detail_parents(pipeline):
    """Map each detail column of the "not applicable" rules to its parent column.

    In these columns the observed values include the fixed fill ("none", dose 0)
    of the patients with a negative parent, while the imputed ones always have
    a positive parent, so they are only comparable among parent = 1 patients.
    """
    imputer = pipeline.named_steps["impute_encode"]
    parents = {c: parent for c, (parent, _) in (imputer.excluded_categories or {}).items()}
    parents.update(imputer.positive_medians or {})
    return parents


def comparison_rows(X, column, parents):
    """Rows on which the imputation of `column` is evaluated (see `detail_parents`)."""
    if column in parents:
        return X[parents[column]] == 1
    return pd.Series(True, index=X.index)


def imputation_distribution_check(X, X_imputed, pipeline):
    """Compare each imputed column before and after the imputation.

    For every column of `X` with missing values, the observed values (before)
    are compared with the complete column after the imputation and with the
    imputed values alone:

    * Nominal and binary columns: total variation distance between category
      frequencies (half the sum of the absolute differences of the
      proportions, between 0 and 1).
    * Other numeric columns (continuous, scores, counts, doses): standardised
      mean difference (difference of means divided by the observed standard
      deviation), ratio of variances after / before and Kolmogorov-Smirnov
      statistic between observed and imputed values.

    The "after" measures summarise how much the imputation changes the
    distribution used downstream; the "imputed" ones show how different the
    imputed patients are from the observed ones. Under missingness at random
    the latter can legitimately differ (KNN imputes from similar patients), so
    the `review` flag is based on the "after" measures only.

    Detail columns of the "not applicable" rules are compared only among the
    patients with a positive parent (`compared_on`, see `detail_parents`).

    `X_imputed` is the output of `impute_original_scale(pipeline, X)`.
    """
    from scipy.stats import ks_2samp

    imputer = pipeline.named_steps["impute_encode"]
    discrete = {c for c, d in zip(imputer.encoded_columns_, imputer.discrete_) if d}
    parents = detail_parents(pipeline)
    rows = []
    for column in X.columns[X.isna().any()]:
        rows_used = comparison_rows(X, column, parents)
        missing = X[column].isna()
        observed = X.loc[rows_used & ~missing, column]
        imputed = X_imputed.loc[rows_used & missing, column]
        after = X_imputed.loc[rows_used, column]
        row = {"column": column, "n_imputed": int(missing.sum()),
               "share_imputed": missing.mean(),
               "compared_on": f"{parents[column]} = 1" if column in parents else "all",
               "share_imputed_compared": (rows_used & missing).sum() / rows_used.sum()}
        if column in imputer.categories or observed.nunique() <= 2:
            row["kind"] = "nominal" if column in imputer.categories else "binary"
            row["tvd_after"] = _category_distance(observed, after)
            row["tvd_imputed"] = _category_distance(observed, imputed)
            row["review"] = row["tvd_after"] > MAX_TVD
        else:
            std = observed.std()
            row["kind"] = "discrete" if column in discrete else "continuous"
            row["smd_after"] = (after.mean() - observed.mean()) / std
            row["smd_imputed"] = (imputed.mean() - observed.mean()) / std
            row["variance_ratio_after"] = after.var() / observed.var()
            row["ks_imputed"] = ks_2samp(observed, imputed).statistic
            low, high = VARIANCE_RATIO_RANGE
            row["review"] = (abs(row["smd_after"]) > MAX_ABS_SMD
                             or not low <= row["variance_ratio_after"] <= high)
        rows.append(row)
    columns = ["column", "kind", "n_imputed", "share_imputed", "compared_on",
               "share_imputed_compared", "smd_after", "smd_imputed",
               "variance_ratio_after", "ks_imputed", "tvd_after", "tvd_imputed", "review"]
    report = pd.DataFrame(rows).reindex(columns=columns)
    return report.sort_values(["review", "share_imputed"], ascending=False,
                              ignore_index=True)


def plot_imputed_distributions(X, X_imputed, columns, pipeline, n_cols=4, bins=20):
    """Density histograms of observed vs imputed values for numeric columns.

    One panel per column: the observed values (before imputation) and the
    values imputed for the patients in which the column was missing, on the
    same bins so their shapes can be compared. Detail columns are restricted
    to the patients with a positive parent, as in `imputation_distribution_check`.
    """
    import matplotlib.pyplot as plt

    parents = detail_parents(pipeline)
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.6 * n_rows),
                             squeeze=False)
    for ax, column in zip(axes.flat, columns):
        rows_used = comparison_rows(X, column, parents)
        missing = X[column].isna()
        observed = X.loc[rows_used & ~missing, column]
        imputed = X_imputed.loc[rows_used & missing, column]
        edges = np.histogram_bin_edges(X_imputed.loc[rows_used, column], bins=bins)
        ax.hist(observed, bins=edges, density=True, histtype="step", linewidth=2,
                color="#2a78d6", label="observed")
        ax.hist(imputed, bins=edges, density=True, histtype="step", linewidth=2,
                color="#eb6834", label="imputed")
        subset = f", {parents[column]} = 1" if column in parents else ""
        ax.set_title(f"{column}\n({len(imputed) / rows_used.sum():.0%} imputed{subset})",
                     fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(columns):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def save_cv_folds(X, y, assignments, fold_prefix, n_neighbors=5, X_unlabelled=None,
                  metric="nan_euclidean"):
    """Fit the fitted stage on every training fold and save both splits of each fold.

    For each (repeat, fold) of `assignments` (see `make_stratified_folds`) writes
    `<fold_prefix>_repeat<r>_fold<k>_train.csv` and `..._test.csv`: the imputed,
    encoded and standardised features, `row_id` (the row position in `X`) and
    the target. Returns one summary row per fold.

    With `X_unlabelled` (same columns as `X`, no target), those patients are added
    to every training fold: the imputer and the scaler learn from them, they are
    saved in the training file with a missing target (so dimensionality reduction
    can use them while regressors skip them) and get `row_id` len(X), len(X) + 1,
    ... The test patients and the labelled training patients are the same as
    without them. Categories that only appear in `X_unlabelled` are imputed (see
    `mask_unseen_categories`), so the columns are the same too. `metric` selects
    how the KNN neighbours are found (see OneHotKNNImputer).
    """
    target = sanitise_name(TARGET)
    if X_unlabelled is not None and len(X_unlabelled):
        X_unlabelled, _ = mask_unseen_categories(X_unlabelled[X.columns], X)
        X_unlabelled = X_unlabelled.set_axis(len(X) + np.arange(len(X_unlabelled)))
        y_unlabelled = pd.Series(np.nan, index=X_unlabelled.index)
    else:
        X_unlabelled, y_unlabelled = X.iloc[:0], y.iloc[:0]

    summary = []
    for (repeat, fold), test_rows in assignments.groupby(["repeat", "fold"])["row_id"]:
        in_test = X.index.isin(test_rows)
        splits = {"train": (pd.concat([X[~in_test], X_unlabelled]),
                            pd.concat([y[~in_test], y_unlabelled])),
                  "test": (X[in_test], y[in_test])}
        # Categories come from the labelled rows, which have all the categories left
        imputer = build_imputation_pipeline(X, n_neighbors=n_neighbors, metric=metric)
        imputer.fit(splits["train"][0])
        for name, (features, target_values) in splits.items():
            imputed = imputer.transform(features)
            assert imputed.notna().all().all(), f"missing values left in {name}"
            imputed.insert(0, "row_id", features.index)
            imputed[target] = target_values.to_numpy()
            imputed.to_csv(f"{fold_prefix}_repeat{repeat}_fold{fold}_{name}.csv", index=False)
        summary.append({"repeat": repeat, "fold": fold,
                        "n_train": int((~in_test).sum()), "n_test": int(in_test.sum()),
                        "n_unlabelled": len(X_unlabelled),
                        "median FGF-23 train": y[~in_test].median(),
                        "median FGF-23 test": y[in_test].median()})
    return pd.DataFrame(summary)
