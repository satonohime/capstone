USE [EDBWarehouse];
GO

SET NOCOUNT ON;
GO

IF OBJECT_ID('[dbo].[Dim_Jockey]', 'U') IS NULL
BEGIN
    CREATE TABLE [dbo].[Dim_Jockey] (
        Jockey_SK INT IDENTITY(1,1) NOT NULL,
        
        -- Natural Key
        KisyuCode CHAR(5) NOT NULL,             -- 騎手コード (JRA Jockey Code 5-digit)
        
        -- Descriptive & Identity Attributes (NVARCHAR for CJK glyph preservation)
        KisyuName NVARCHAR(34) NOT NULL,        -- 騎手名本名 (全角17文字)
        KisyuNameKana NVARCHAR(30) NULL,        -- 騎手名カナ (半角ｶﾅ, normalized single-space)
        KisyuRyakusyo NVARCHAR(10) NULL,        -- 騎手名略称 (全角4文字)
        KisyuNameEng VARCHAR(80) NULL,          -- 騎手名欧字
        SexCD CHAR(1) NULL,                     -- 性別コード (1:男, 2:女)
        TozaiCD CHAR(1) NULL,                   -- 東西所属コード <コード表 2013> (1:美浦, 2:栗東, 3:地方, 4:外国)
        Syotai NVARCHAR(10) NULL,               -- 招待・地方所属地域名
        SikakuCD CHAR(1) NULL,                  -- 騎手資格コード (1:平地, 2:障害, 3:平地・障害)
        MinaraiCD CHAR(1) NULL,                 -- 見習騎手区分コード (0:一般, 1:☆1kg減, 2:△2kg減, 3:▲3kg減, 4:★4kg減)
        ChokyosiCode CHAR(5) NULL,              -- 所属調教師コード (5桁)
        ChokyosiRyakusyo NVARCHAR(10) NULL,     -- 所属調教師略称 (全角4文字)
        
        -- Licensing & Career Timeline
        BirthDate DATE NULL,                    -- 生年月日
        IssueDate DATE NULL,                    -- 免許交付年月日
        DelDate DATE NULL,                      -- 免許抹消年月日
        DelKubun TINYINT NOT NULL DEFAULT 0,    -- 抹消区分 (0:現役, 1:抹消)
        
        -- Warehouse Metadata (Compact 6-byte DATETIME2(0))
        Created_Timestamp DATETIME2(0) NOT NULL DEFAULT GETDATE(),
        Updated_Timestamp DATETIME2(0) NOT NULL DEFAULT GETDATE(),

        CONSTRAINT PK_Dim_Jockey PRIMARY KEY CLUSTERED (Jockey_SK)
    );
END;
GO

-- Ensure Sentinel Entity (Jockey_SK = 0) exists
IF NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Jockey] WHERE Jockey_SK = 0)
BEGIN
    SET IDENTITY_INSERT [dbo].[Dim_Jockey] ON;
    INSERT INTO [dbo].[Dim_Jockey] (
        Jockey_SK, KisyuCode, KisyuName, KisyuNameKana, KisyuRyakusyo, KisyuNameEng,
        SexCD, TozaiCD, Syotai, SikakuCD, MinaraiCD, ChokyosiCode, ChokyosiRyakusyo,
        BirthDate, IssueDate, DelDate, DelKubun
    )
    VALUES (
        0, '00000', N'不明', N'ﾌﾒｲ', N'不明', 'Unknown',
        '0', '0', NULL, '0', '0', NULL, NULL,
        NULL, NULL, NULL, 1
    );
    SET IDENTITY_INSERT [dbo].[Dim_Jockey] OFF;
END;
GO

-- Ensure all 3 Nonclustered Indexes exist
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Jockey]') AND name = 'UQ_Dim_Jockey_KisyuCode')
    CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Jockey_KisyuCode 
    ON [dbo].[Dim_Jockey] (KisyuCode);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Jockey]') AND name = 'IX_Dim_Jockey_Affiliation')
    CREATE NONCLUSTERED INDEX IX_Dim_Jockey_Affiliation 
    ON [dbo].[Dim_Jockey] (TozaiCD, DelKubun) 
    INCLUDE (KisyuName, MinaraiCD);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Jockey]') AND name = 'IX_Dim_Jockey_Trainer')
    CREATE NONCLUSTERED INDEX IX_Dim_Jockey_Trainer 
    ON [dbo].[Dim_Jockey] (ChokyosiCode) 
    WHERE ChokyosiCode IS NOT NULL;
GO