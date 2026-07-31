TRANSACTION_PATH = "data/raw/train_transaction.csv"
IDENTITY_PATH = "data/raw/train_identity.csv"

BEST_PARAM = {
    'booster': 'dart',
    'lambda': 0.020507053463667487,
    'alpha': 0.00020247471800450897,
    'subsample': 0.90645212033356,
    'colsample_bytree': 0.8518761057364588,
    'max_depth': 9, 
    'min_child_weight': 2,
    'eta': 0.2523170285096964,
    'gamma': 1.6249998983347517e-08,
    'grow_policy': 'depthwise',
    'sample_type': 'weighted',
    'normalize_type': 'tree',
    'rate_drop': 0.00015447413824553802,
    'skip_drop': 0.4215117346958817,
    'num_boost_round': 380
    }

GBM_BEST_PARAM = {
    'lambda_l1': 1.925584168113681e-05,
    'lambda_l2': 3.061419825296973e-07,
    'num_leaves': 239,
    'feature_fraction': 0.9608707142478429,
    'bagging_fraction': 0.9022292824022092,
    'bagging_freq': 3,
    'min_child_samples': 42,
    'num_boost_round': 381
    }


ORDINAL_COLUMNS = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "M4",
    "id_15",
    "id_30",
    "id_31",
    "id_33",
    "id_34",
    # "id_27",
    # "id_23",
    "DeviceType",
    "DeviceInfo"
]

TF_COLUMNS = [
    "M1", "M2", "M3",
    "M5", "M6", "M7", "M8", "M9",
    "id_35", "id_36", "id_37", "id_38"
]

FOUND_COLUMNS = ["id_12", "id_16", "id_29"]

TF_MAP = {
    "T": 1,
    "F": 0,
    "missing": -1
}

FOUND_MAP = {
    "Found": 1,
    "NotFound": 0,
    "missing": -1
}

ID28_MAP = {
    "Found": 1,
    "New": 0,
    "missing": -1
}


TRANSACTION = [
    'TransactionID', 'isFraud', 'TransactionDT', 'TransactionAmt', 'ProductCD',
    'card1', 'card2', 'card3', 'card4', 'card5', 'card6', 'addr1', 'addr2', 'dist1', 
    'dist2', 'P_emaildomain', 'R_emaildomain', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 
    'C7', 'C8', 'C9', 'C10', 'C11', 'C12', 'C13', 'C14', 'D1', 'D2', 'D3', 'D4', 
    'D5', 'D6', 'D7', 'D8', 'D9', 'D10', 'D11', 'D12', 'D13', 'D14', 'D15', 'M1', 
    'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M9', 'V1', 'V2', 'V3', 'V4', 'V5', 
    'V6', 'V7', 'V8', 'V9', 'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 
    'V17', 'V18', 'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 
    'V28', 'V29', 'V30', 'V31', 'V32', 'V33', 'V34', 'V35', 'V36', 'V37', 'V38', 
    'V39', 'V40', 'V41', 'V42', 'V43', 'V44', 'V45', 'V46', 'V47', 'V48', 'V49', 
    'V50', 'V51', 'V52', 'V53', 'V54', 'V55', 'V56', 'V57', 'V58', 'V59', 'V60', 
    'V61', 'V62', 'V63', 'V64', 'V65', 'V66', 'V67', 'V68', 'V69', 'V70', 'V71', 
    'V72', 'V73', 'V74', 'V75', 'V76', 'V77', 'V78', 'V79', 'V80', 'V81', 'V82', 
    'V83', 'V84', 'V85', 'V86', 'V87', 'V88', 'V89', 'V90', 'V91', 'V92', 'V93', 
    'V94', 'V95', 'V96', 'V97', 'V98', 'V99', 'V100', 'V101', 'V102', 'V103', 
    'V104', 'V105', 'V106', 'V107', 'V108', 'V109', 'V110', 'V111', 'V112', 'V113', 
    'V114', 'V115', 'V116', 'V117', 'V118', 'V119', 'V120', 'V121', 'V122', 'V123', 
    'V124', 'V125', 'V126', 'V127', 'V128', 'V129', 'V130', 'V131', 'V132', 'V133', 
    'V134', 'V135', 'V136', 'V137', 'V138', 'V139', 'V140', 'V141', 'V142', 'V143', 
    'V144', 'V145', 'V146', 'V147', 'V148', 'V149', 'V150', 'V151', 'V152', 'V153', 
    'V154', 'V155', 'V156', 'V157', 'V158', 'V159', 'V160', 'V161', 'V162', 'V163', 
    'V164', 'V165', 'V166', 'V167', 'V168', 'V169', 'V170', 'V171', 'V172', 'V173', 
    'V174', 'V175', 'V176', 'V177', 'V178', 'V179', 'V180', 'V181', 'V182', 'V183', 
    'V184', 'V185', 'V186', 'V187', 'V188', 'V189', 'V190', 'V191', 'V192', 'V193', 
    'V194', 'V195', 'V196', 'V197', 'V198', 'V199', 'V200', 'V201', 'V202', 'V203', 
    'V204', 'V205', 'V206', 'V207', 'V208', 'V209', 'V210', 'V211', 'V212', 'V213', 
    'V214', 'V215', 'V216', 'V217', 'V218', 'V219', 'V220', 'V221', 'V222', 'V223', 
    'V224', 'V225', 'V226', 'V227', 'V228', 'V229', 'V230', 'V231', 'V232', 'V233', 
    'V234', 'V235', 'V236', 'V237', 'V238', 'V239', 'V240', 'V241', 'V242', 'V243', 
    'V244', 'V245', 'V246', 'V247', 'V248', 'V249', 'V250', 'V251', 'V252', 'V253', 
    'V254', 'V255', 'V256', 'V257', 'V258', 'V259', 'V260', 'V261', 'V262', 'V263', 
    'V264', 'V265', 'V266', 'V267', 'V268', 'V269', 'V270', 'V271', 'V272', 'V273', 
    'V274', 'V275', 'V276', 'V277', 'V278', 'V279', 'V280', 'V281', 'V282', 'V283', 
    'V284', 'V285', 'V286', 'V287', 'V288', 'V289', 'V290', 'V291', 'V292', 'V293', 
    'V294', 'V295', 'V296', 'V297', 'V298', 'V299', 'V300', 'V301', 'V302', 'V303', 
    'V304', 'V305', 'V306', 'V307', 'V308', 'V309', 'V310', 'V311', 'V312', 'V313', 
    'V314', 'V315', 'V316', 'V317', 'V318', 'V319', 'V320', 'V321', 'V322', 'V323', 
    'V324', 'V325', 'V326', 'V327', 'V328', 'V329', 'V330', 'V331', 'V332', 'V333', 
    'V334', 'V335', 'V336', 'V337', 'V338', 'V339'
]

IDENTITY = [
    'TransactionID', 'id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06', 'id_07', 'id_08', 'id_09', 
    'id_10', 'id_11', 'id_12', 'id_13', 'id_14', 'id_15', 'id_16', 'id_17', 'id_18', 'id_19', 'id_20', 
    'id_21', 'id_22', 'id_23', 'id_24', 'id_25', 'id_26', 'id_27', 'id_28', 'id_29', 'id_30', 'id_31', 
    'id_32', 'id_33', 'id_34', 'id_35', 'id_36', 'id_37', 'id_38', 'DeviceType', 'DeviceInfo'
    ]


transaction_sample = {
    "TransactionID": 2987000,
    "isFraud": 0,
    "TransactionDT": 86400,
    "TransactionAmt": 68.50,
    "ProductCD": "W",

    # Card Information
    "card1": 13926,
    "card2": 321.0,
    "card3": 150.0,
    "card4": "visa",
    "card5": 142.0,
    "card6": "credit",

    # Address
    "addr1": 315.0,
    "addr2": 87.0,
    "dist1": 19.0,
    "dist2": None,

    # Email
    "P_emaildomain": "gmail.com",
    "R_emaildomain": "gmail.com",

    # C Features
    "C1": 1,
    "C2": 1,
    "C3": 0,
    "C4": 0,
    "C5": 0,
    "C6": 1,
    "C7": 0,
    "C8": 1,
    "C9": 1,
    "C10": 1,
    "C11": 1,
    "C12": 0,
    "C13": 1,
    "C14": 1,

    # D Features
    "D1": 0.0,
    "D2": None,
    "D3": 0.0,
    "D4": None,
    "D5": None,
    "D6": None,
    "D7": None,
    "D8": None,
    "D9": None,
    "D10": 0.0,
    "D11": 0.0,
    "D12": None,
    "D13": None,
    "D14": None,
    "D15": 0.0,

    # M Features
    "M1": "T",
    "M2": "T",
    "M3": "T",
    "M4": "M0",
    "M5": "F",
    "M6": "T",
    "M7": None,
    "M8": None,
    "M9": "T",

    # V Features (sample values)
    "V1": 1.0,
    "V2": 1.0,
    "V3": 0.0,
    "V4": 0.0,
    "V5": 1.0,
    "V6": 0.0,
    "V7": 1.0,
    "V8": 0.0,
    "V9": 1.0,
    "V10": 0.0,

    # Remaining V features initialized to None
    **{f"V{i}": None for i in range(11, 340)}
}

identity_sample = {
    "TransactionID": 2987000,
    "id_01": -5.0,
    "id_02": 70787.0,
    "id_03": 0.0,
    "id_04": 0.0,
    "id_05": -10.0,
    "id_06": -100.0,
    "id_07": None,
    "id_08": None,
    "id_09": 0.0,
    "id_10": 0.0,
    "id_11": 100.0,
    "id_12": "NotFound",
    "id_13": 52.0,
    "id_14": None,
    "id_15": "Found",
    "id_16": "Found",
    "id_17": 166.0,
    "id_18": 15.0,
    "id_19": 542.0,
    "id_20": 144.0,
    "id_21": None,
    "id_22": None,
    "id_23": None,
    "id_24": None,
    "id_25": None,
    "id_26": None,
    "id_27": None,
    "id_28": "Found",
    "id_29": "Found",
    "id_30": "Windows 10",
    "id_31": "chrome 69.0",
    "id_32": 24.0,
    "id_33": "1920x1080",
    "id_34": "match_status:2",
    "id_35": "T",
    "id_36": "F",
    "id_37": "T",
    "id_38": "T",
    "DeviceType": "desktop",
    "DeviceInfo": "Windows"
}
