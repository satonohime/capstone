CREATE UNIQUE INDEX UIDX_DimHorse_DimHorse_KettoNum_Filtered
ON EDBWarehouse.dbo.Dim_Horse (KettoNum)
WHERE KettoNum <> '0000000000';

--Composite Index for Pedigree
CREATE INDEX IDX_DimHorse_Pedigree 
ON EDBWarehouse.dbo.Dim_Horse (Sire_KettoNum, Dam_KettoNum)
INCLUDE (HorseName);

--Unique Index on the Composite Natural Key
CREATE UNIQUE INDEX UIDX_DimRace_NaturalKey 
ON EDBWarehouse.dbo.Dim_Race (Year, MonthDay, JyoCD, RaceNum);

--Index for temporal splitting
CREATE INDEX IDX_DimRace_Usage 
ON EDBWarehouse.dbo.Dim_Race (Data_Usage_Type)
INCLUDE (Race_SK, Year, MonthDay);

--Index for joining to Horse dimension
CREATE INDEX IDX_FactResults_HorseSK 
ON EDBWarehouse.dbo.Fact_Results (Horse_SK)
INCLUDE (KakuteiJyuni, Time_Seconds);

--Index for joining to Race dimension
CREATE INDEX IDX_FactResults_RaceSK 
ON EDBWarehouse.dbo.Fact_Results (Race_SK);

--Performance Index for Training/Testing data retrieval
CREATE INDEX IDX_FactResults_ML_Split 
ON EDBWarehouse.dbo.Fact_Results (Data_Usage_Type)
INCLUDE (Race_SK, Horse_SK, KakuteiJyuni);