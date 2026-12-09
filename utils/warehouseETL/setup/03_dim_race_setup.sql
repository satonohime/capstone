USE [EDBWarehouse];
GO

SET NOCOUNT ON;
GO

IF OBJECT_ID('[dbo].[Dim_Race]', 'U') IS NULL
BEGIN
    CREATE TABLE [dbo].[Dim_Race] (
        Race_SK INT IDENTITY(1,1) NOT NULL,
        
        -- Composite Natural Key Components (Manual No 4 - 9)
        Year CHAR(4) NOT NULL,                  -- 開催年 (西暦4桁 yyyy)
        MonthDay CHAR(4) NOT NULL,              -- 開催月日 (各2桁 mmdd)
        JyoCD CHAR(2) NOT NULL,                 -- 競馬場コード <コード表 2001> (01-10)
        Kaiji CHAR(2) NOT NULL,                 -- 開催回[第N回]
        Nichiji CHAR(2) NOT NULL,               -- 開催日目[N日目]
        RaceNum CHAR(2) NOT NULL,               -- レース番号 (01-12)
        
        -- Date & Schedule Attributes
        RaceDate DATE NULL,                     -- Standardized Calendar Date (ISO Style 112 from Year + MonthDay)
        YoubiCD CHAR(1) NULL,                   -- 曜日コード <コード表 2002> (1:月..7:日)
        HassoTime TIME(0) NULL,                 -- 発走時刻 (Parsed from 'hhmm')
        
        -- Race Identity & Titles (NVARCHAR for Japanese CJK glyph preservation)
        TokuNum VARCHAR(4) NULL,                -- 特別競走番号
        Hondai NVARCHAR(60) NOT NULL,           -- 競走名本題 (全角30文字)
        Fukudai NVARCHAR(60) NULL,              -- 競走名副題 (全角30文字)
        Kakko NVARCHAR(60) NULL,                -- 競走名カッコ内 (全角30文字)
        HondaiEng VARCHAR(120) NULL,            -- 競走名本題欧字
        FukudaiEng VARCHAR(120) NULL,           -- 競走名副題欧字
        KakkoEng VARCHAR(120) NULL,             -- 競走名カッコ内欧字
        Ryakusyo10 NVARCHAR(20) NULL,           -- 競走名略称10文字 (全角10文字)
        Ryakusyo6 NVARCHAR(12) NULL,            -- 競走名略称6文字 (全角6文字)
        Ryakusyo3 NVARCHAR(6) NULL,             -- 競走名略称3文字 (全角3文字)
        Kubun CHAR(1) NULL,                     -- 区分
        Nkai VARCHAR(3) NULL,                   -- 回数 (第N回)
        
        -- Race Rules, Conditions & Classifications (Raw 'CD' preserved as is)
        GradeCD CHAR(1) NULL,                   -- グレードコード <コード表 2003>
        SyubetuCD CHAR(2) NULL,                 -- 競走種別コード <コード表 2005>
        KigoCD VARCHAR(3) NULL,                 -- 競走記号コード <コード表 2006>
        JyuryoCD CHAR(1) NULL,                  -- 重量種別コード <コード表 2008>
        JyokenCD1 VARCHAR(3) NULL,              -- 競走条件コード1 <コード表 2007>
        JyokenCD2 VARCHAR(3) NULL,              -- 競走条件コード2 <コード表 2007>
        JyokenCD3 VARCHAR(3) NULL,              -- 競走条件コード3 <コード表 2007>
        JyokenCD4 VARCHAR(3) NULL,              -- 競走条件コード4 <コード表 2007>
        JyokenCD5 VARCHAR(3) NULL,              -- 競走条件コード5 <コード表 2007>
        
        -- Course & Track Specifications
        Kyori SMALLINT NOT NULL,                -- 距離 (Meters)
        TrackCD CHAR(2) NOT NULL,               -- トラックコード <コード表 2009>
        CourseKubunCD VARCHAR(2) NULL,          -- コース区分 (A, B, C, etc. - 直接値)
        
        -- Purse & Economic Valuation (本賞金 1着〜5着 in thousands JPY)
        Honsyokin1 INT NULL,                    -- 本賞金1着 (千円単位)
        Honsyokin2 INT NULL,                    -- 本賞金2着 (千円単位)
        Honsyokin3 INT NULL,                    -- 本賞金3着 (千円単位)
        Honsyokin4 INT NULL,                    -- 本賞金4着 (千円単位)
        Honsyokin5 INT NULL,                    -- 本賞金5着 (千円単位)
        
        -- Added Money (付加賞金 1着〜5着 in thousands JPY)
        Fukasyokin1 INT NULL,                   -- 付加賞金1着 (千円単位)
        Fukasyokin2 INT NULL,                   -- 付加賞金2着 (千円単位)
        Fukasyokin3 INT NULL,                   -- 付加賞金3着 (千円単位)
        Fukasyokin4 INT NULL,                   -- 付加賞金4着 (千円単位)
        Fukasyokin5 INT NULL,                   -- 付加賞金5着 (千円単位)
        
        -- Sectional Pace Dynamics (ML Feature Engineering)
        HaronTimeS3 DECIMAL(4,1) NULL,          -- 前3ハロン (前600m split time in seconds)
        HaronTimeL3 DECIMAL(4,1) NULL,          -- 後3ハロン (後600m / 上がり3F in seconds)
        Pace_Delta DECIMAL(4,1) NULL,           -- Pace Differential (S3 - L3)
        
        -- Corner Layout & Passing Positions
        Corner1 TINYINT NULL,                   -- 第1コーナー
        Corner2 TINYINT NULL,                   -- 第2コーナー
        Corner3 TINYINT NULL,                   -- 第3コーナー
        Corner4 TINYINT NULL,                   -- 第4コーナー
        Syukaisu1 TINYINT NULL,                 -- 第1コーナー周回数
        Syukaisu2 TINYINT NULL,                 -- 第2コーナー周回数
        Syukaisu3 TINYINT NULL,                 -- 第3コーナー周回数
        Syukaisu4 TINYINT NULL,                 -- 第4コーナー周回数
        TotalCorners TINYINT NOT NULL DEFAULT 0,-- Total sum of corner pass checkpoints
        
        -- Environment & Starters (Raw 'CD' preserved as is)
        TenkoCD CHAR(1) NULL,                   -- 天候コード <コード表 2011>
        SibaBabaCD CHAR(1) NULL,                -- 芝馬場状態コード <コード表 2010>
        DirtBabaCD CHAR(1) NULL,                -- ダート馬場状態コード <コード表 2010>
        TorokuTosu TINYINT NULL,                -- 登録頭数
        SyussoTosu TINYINT NULL,                -- 出走頭数
        NyusenTosu TINYINT NULL,                -- 入線頭数
        
        -- Warehouse Metadata (Compact 6-byte DATETIME2(0))
        Created_Timestamp DATETIME2(0) NOT NULL DEFAULT GETDATE(),
        Updated_Timestamp DATETIME2(0) NOT NULL DEFAULT GETDATE(),

        CONSTRAINT PK_Dim_Race PRIMARY KEY CLUSTERED (Race_SK)
    );
END;
GO

-- Ensure all 4 Nonclustered Indexes exist
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'UQ_Dim_Race_NaturalKey')
    CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Race_NaturalKey 
    ON [dbo].[Dim_Race] (Year, MonthDay, JyoCD, Kaiji, Nichiji, RaceNum);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Date_Track')
    CREATE NONCLUSTERED INDEX IX_Dim_Race_Date_Track 
    ON [dbo].[Dim_Race] (RaceDate, JyoCD, TrackCD, Kyori);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Conditions')
    CREATE NONCLUSTERED INDEX IX_Dim_Race_Conditions 
    ON [dbo].[Dim_Race] (GradeCD, JyuryoCD, SyubetuCD, JyokenCD1);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Weather_Track')
    CREATE NONCLUSTERED INDEX IX_Dim_Race_Weather_Track 
    ON [dbo].[Dim_Race] (TenkoCD, SibaBabaCD, DirtBabaCD);
GO