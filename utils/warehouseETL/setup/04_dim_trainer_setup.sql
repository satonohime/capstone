USE [EDBWarehouse];
GO

SET NOCOUNT ON;
GO

IF OBJECT_ID('[dbo].[Dim_Trainer]', 'U') IS NULL
BEGIN
    CREATE TABLE [dbo].[Dim_Trainer] (
        Trainer_SK INT IDENTITY(1,1) NOT NULL,
        
        -- Natural Key
        ChokyosiCode CHAR(5) NOT NULL,          -- 調教師コード (JRA Trainer Code 5-digit)
        
        -- Descriptive & Identity Attributes (NVARCHAR for CJK glyph preservation)
        ChokyosiName NVARCHAR(34) NOT NULL,     -- 調教師名本名 (全角17文字)
        ChokyosiNameKana NVARCHAR(30) NULL,     -- 調教師名カナ (半角ｶﾅ, normalized single-space)
        ChokyosiRyakusyo NVARCHAR(10) NULL,     -- 調教師名略称 (全角4文字)
        ChokyosiNameEng VARCHAR(80) NULL,       -- 調教師名欧字
        SexCD CHAR(1) NULL,                     -- 性別コード (1:男, 2:女)
        TozaiCD CHAR(1) NULL,                   -- 東西所属コード <コード表 2013> (1:美浦, 2:栗東, 3:地方, 4:外国)
        Syotai NVARCHAR(10) NULL,               -- 招待・地方所属地域名
        
        -- Licensing & Career Timeline
        BirthDate DATE NULL,                    -- 生年月日
        IssueDate DATE NULL,                    -- 免許交付年月日
        DelDate DATE NULL,                      -- 免許抹消年月日
        DelKubun TINYINT NOT NULL DEFAULT 0,    -- 抹消区分 (0:現役, 1:抹消)
        
        -- Warehouse Metadata (Compact 6-byte DATETIME2(0))
        Created_Timestamp DATETIME2(0) NOT NULL DEFAULT GETDATE(),
        Updated_Timestamp DATETIME2(0) NOT NULL DEFAULT GETDATE(),

        CONSTRAINT PK_Dim_Trainer PRIMARY KEY CLUSTERED (Trainer_SK)
    );
END;
GO

-- Ensure Sentinel Entity (Trainer_SK = 0) exists
IF NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Trainer] WHERE Trainer_SK = 0)
BEGIN
    SET IDENTITY_INSERT [dbo].[Dim_Trainer] ON;
    INSERT INTO [dbo].[Dim_Trainer] (
        Trainer_SK, ChokyosiCode, ChokyosiName, ChokyosiNameKana, ChokyosiRyakusyo, ChokyosiNameEng,
        SexCD, TozaiCD, Syotai, BirthDate, IssueDate, DelDate, DelKubun
    )
    VALUES (
        0, '00000', N'不明', N'ﾌﾒｲ', N'不明', 'Unknown',
        '0', '0', NULL, NULL, NULL, NULL, 1
    );
    SET IDENTITY_INSERT [dbo].[Dim_Trainer] OFF;
END;
GO

-- Ensure both Nonclustered Indexes exist
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Trainer]') AND name = 'UQ_Dim_Trainer_ChokyosiCode')
    CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Trainer_ChokyosiCode 
    ON [dbo].[Dim_Trainer] (ChokyosiCode);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Trainer]') AND name = 'IX_Dim_Trainer_Affiliation')
    CREATE NONCLUSTERED INDEX IX_Dim_Trainer_Affiliation 
    ON [dbo].[Dim_Trainer] (TozaiCD, DelKubun) 
    INCLUDE (ChokyosiName);
GO