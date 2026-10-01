INSERT INTO EDBWarehouse.dbo.Dim_Horse (
    Bamei,
    KettoNum, 
    BirthDate, 
    SexCode,
    Sire_KettoNum, 
    Dam_KettoNum,
    BreederCode,
    SanchiName
)
SELECT 
    Bamei,
    KettoNum,
    CAST(BirthDate AS DATE),
    CAST(SexCD AS INT),
    Ketto3InfoHansyokuNum1,
    Ketto3InfoHansyokuNum2,
    BreederCode,
    CAST(SanchiName AS NVARCHAR(50))
FROM everydb.dbo.N_UMA;

INSERT INTO EDBWarehouse.dbo.Dim_Horse (
    Bamei,
    KettoNum,
    BirthDate, 
    SexCode,
    Sire_KettoNum, 
    Dam_KettoNum,
    BreederCode,
    SanchiName
)
SELECT 
    Bamei,
    KettoNum,
    ISNULL(
        DATEFROMPARTS(NULLIF(BirthYear, '0000'), 1, 1), 
        '1900-01-01'
    ),
    0,
    ISNULL(HansyokuFNum, '0000000000'),
    ISNULL(HansyokuMNum, '0000000000'),         
    '00000000',                                   
    ISNULL(NULLIF(TRIM(SanchiName), ''), N'不詳')
FROM everydb.dbo.N_HANSYOKU h
WHERE NOT EXISTS (
    SELECT 1 FROM EDBWarehouse.dbo.Dim_Horse d 
    WHERE d.KettoNum = h.KettoNum
);