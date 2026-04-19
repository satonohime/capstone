INSERT INTO EDB2Warehouse.dbo.Dim_Horse (
    KettoNum, 
    HorseName, 
    BirthDate, 
    SexCode, 
    HairCode,
    Sire_KettoNum, 
    Dam_KettoNum,
    RegDate,
    BreederCode,
    SanchiName,
    Source_System
)
SELECT 
    KettoNum,
    CAST(Bamei AS NVARCHAR(100)),
    CAST(BirthDate AS DATE),
    CAST(SexCD AS INT),
    KeiroCD,
    Ketto3InfoHansyokuNum1,
    Ketto3InfoHansyokuNum2,
    CAST(RegDate AS DATE),
    BreederCode,
    CAST(SanchiName AS NVARCHAR(50)),
    'UMA'
FROM everydb2.dbo.N_UMA;

INSERT INTO EDB2Warehouse.dbo.Dim_Horse (
    KettoNum, 
    HorseName, 
    BirthDate, 
    SexCode, 
    HairCode,
    Sire_KettoNum, 
    Dam_KettoNum,
    RegDate,
    BreederCode,
    SanchiName,
    Source_System
)
SELECT 
    KettoNum,
    CAST(Bamei AS NVARCHAR(100)),
    CAST(CONCAT(BirthYear, '0101') AS DATE),
    0,
    N'00',
    ISNULL(HansyokuFNum, '0000000000'),
    ISNULL(HansyokuMNum, '0000000000'),
    NULL,                                        
    '00000000',                                   
    ISNULL(NULLIF(TRIM(SanchiName), ''), N'不詳'),  
    'HANSYOKU'
FROM everydb2.dbo.N_HANSYOKU h
WHERE NOT EXISTS (
    SELECT 1 FROM EDB2Warehouse.dbo.Dim_Horse d 
    WHERE d.KettoNum = h.KettoNum
);