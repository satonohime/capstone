USE [EDBWarehouse];
GO

SET NOCOUNT ON;
GO

IF OBJECT_ID('[dbo].[Fact_Results]', 'U') IS NULL
BEGIN
    CREATE TABLE [dbo].[Fact_Results] (
        Fact_SK BIGINT IDENTITY(1,1) NOT NULL,
        
        -- Dimension Foreign Keys (Surrogate Keys)
        Race_SK INT NOT NULL,
        Horse_SK INT NOT NULL,
        Jockey_SK INT NOT NULL,
        Trainer_SK INT NOT NULL,
        
        -- Gate & Draw Specifications
        Wakuban TINYINT NULL,                   -- 枠番 (Bracket number 1-8)
        Umaban TINYINT NOT NULL,                -- 馬番 (Cloth/Gate number 1-18)
        
        -- Target & Performance Metrics
        KakuteiJyuni SMALLINT NULL,             -- 確定着順 (Target y: 1-18, Scratch=NULL, DNF/DQ=99)
        FinishStatusCD VARCHAR(3) NOT NULL DEFAULT '0', -- 異常区分 <コード表 2014> (0:正常, 1:取消, 2:除外, 4:中止, 5:失格)
        Time_Seconds DECIMAL(6,2) NULL,         -- タイム (Converted from 'mssst' to total elapsed seconds)
        HaronTimeL3 DECIMAL(4,1) NULL,          -- 後り3ハロン (Closing 600m split in seconds)
        
        -- Physical & Market Characteristics
        Futan DECIMAL(4,1) NOT NULL,            -- 負担重量 (Weight carried in kg)
        BaTaijyu SMALLINT NULL,                 -- 馬体重 (Body weight in kg)
        ZogenSa SMALLINT NULL,                  -- 増減差 (Body weight delta +/- kg)
        Odds DECIMAL(6,1) NULL,                 -- 単勝オッズ (Win payout multiplier)
        Ninki TINYINT NULL,                     -- 単勝人気順 (Betting favorite rank 1-18)
        
        -- Tactical & Running Checkpoints
        KyakusituKubun CHAR(1) NULL,            -- 脚質 (1:逃げ, 2:先行, 3:差し, 4:追込, 0:初期値)
        Blinker CHAR(1) NULL,                   -- ブリンカー (0:無, 1:着用)
        Jyuni1c TINYINT NULL,                   -- 第1コーナー通過順位
        Jyuni2c TINYINT NULL,                   -- 第2コーナー通過順位
        Jyuni3c TINYINT NULL,                   -- 第3コーナー通過順位
        Jyuni4c TINYINT NULL,                   -- 第4コーナー通過順位
        
        -- JRA Data Mining Model Features (Pre-Merged in N_UMA_RACE)
        DM_Kubun CHAR(1) NULL,                  -- データマイニング区分
        DM_Time_Seconds DECIMAL(6,2) NULL,      -- DM予想タイム (Predicted time in seconds)
        DM_Jyuni TINYINT NULL,                  -- DM予想着順 (Predicted finish position)
        DM_GosaP DECIMAL(5,2) NULL,             -- DM誤差(+) (Upper confidence margin)
        DM_GosaM DECIMAL(5,2) NULL,             -- DM誤差(-) (Lower confidence margin)
        
        -- Warehouse Metadata (Compact 6-byte DATETIME2(0))
        Created_Timestamp DATETIME2(0) NOT NULL DEFAULT GETDATE(),
        Updated_Timestamp DATETIME2(0) NOT NULL DEFAULT GETDATE(),

        -- Clustered on Race_SK, Umaban for optimal ML batch lookups & zero page splits
        CONSTRAINT PK_Fact_Results PRIMARY KEY CLUSTERED (Race_SK, Umaban),
        CONSTRAINT FK_Fact_Results_Race FOREIGN KEY (Race_SK) REFERENCES [dbo].[Dim_Race](Race_SK),
        CONSTRAINT FK_Fact_Results_Horse FOREIGN KEY (Horse_SK) REFERENCES [dbo].[Dim_Horse](Horse_SK),
        CONSTRAINT FK_Fact_Results_Jockey FOREIGN KEY (Jockey_SK) REFERENCES [dbo].[Dim_Jockey](Jockey_SK),
        CONSTRAINT FK_Fact_Results_Trainer FOREIGN KEY (Trainer_SK) REFERENCES [dbo].[Dim_Trainer](Trainer_SK)
    );
END;
GO

-- Ensure Metadata Columns Exist on Pre-Existing Tables
IF COL_LENGTH('[dbo].[Fact_Results]', 'Created_Timestamp') IS NULL
    ALTER TABLE [dbo].[Fact_Results]
    ADD Created_Timestamp DATETIME2(0) NOT NULL
        CONSTRAINT DF_Fact_Results_Created_Timestamp DEFAULT GETDATE();

IF COL_LENGTH('[dbo].[Fact_Results]', 'Updated_Timestamp') IS NULL
    ALTER TABLE [dbo].[Fact_Results]
    ADD Updated_Timestamp DATETIME2(0) NOT NULL
        CONSTRAINT DF_Fact_Results_Updated_Timestamp DEFAULT GETDATE();
GO

-- Ensure all 3 Covering Nonclustered Indexes exist
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Horse')
    CREATE NONCLUSTERED INDEX IX_Fact_Results_Horse 
    ON [dbo].[Fact_Results] (Horse_SK, Race_SK) 
    INCLUDE (KakuteiJyuni, Time_Seconds, HaronTimeL3, Odds);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Jockey')
    CREATE NONCLUSTERED INDEX IX_Fact_Results_Jockey 
    ON [dbo].[Fact_Results] (Jockey_SK, Race_SK) 
    INCLUDE (KakuteiJyuni, Odds);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Trainer')
    CREATE NONCLUSTERED INDEX IX_Fact_Results_Trainer 
    ON [dbo].[Fact_Results] (Trainer_SK, Race_SK) 
    INCLUDE (KakuteiJyuni, Odds);
GO