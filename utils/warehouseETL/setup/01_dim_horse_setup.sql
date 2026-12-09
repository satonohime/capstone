USE [EDBWarehouse];
GO

SET NOCOUNT ON;
GO

IF OBJECT_ID('[dbo].[Dim_Horse]', 'U') IS NULL
BEGIN
    CREATE TABLE [dbo].[Dim_Horse] (
        Horse_SK INT IDENTITY(1,1) NOT NULL,
        
        -- Dual Natural Keys (Racing & Breeding Identifiers)
        KettoNum VARCHAR(10) NULL,
        HansyokuNum VARCHAR(10) NULL,
        
        -- Descriptive & Biological Attributes
        Bamei NVARCHAR(36) NOT NULL,
        BameiKana NVARCHAR(30) NULL,
        SexCD CHAR(1) NOT NULL,
        BirthYear SMALLINT NULL,
        HinsyuCD CHAR(1) NULL,
        KeiroCD VARCHAR(2) NULL,
        
        -- Commercial Provenance & Connections Attributes
        BreederCode VARCHAR(8) NULL,
        BanusiCode VARCHAR(6) NULL,
        SanchiName NVARCHAR(30) NULL,
        
        -- Pedigree Natural Keys (Standardized on HansyokuNum)
        Sire_HansyokuNum VARCHAR(10) NULL,
        Dam_HansyokuNum VARCHAR(10) NULL,
        BroodmareSire_HansyokuNum VARCHAR(10) NULL,
        
        -- Pedigree Self-Referential Surrogate Keys
        Sire_Horse_SK INT NULL,
        Dam_Horse_SK INT NULL,
        BroodmareSire_Horse_SK INT NULL,
        
        -- Lifecycle & Career Status
        DelKubun TINYINT NOT NULL DEFAULT 0,
        RegDate DATE NULL,
        DelDate DATE NULL,
        
        -- Warehouse Metadata
        Created_Timestamp DATETIME2 NOT NULL DEFAULT GETDATE(),
        Updated_Timestamp DATETIME2 NOT NULL DEFAULT GETDATE(),

        CONSTRAINT PK_Dim_Horse PRIMARY KEY CLUSTERED (Horse_SK)
    );
END;
GO

-- Ensure Unknown Sentinel Entity (Horse_SK = 0) exists
IF NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Horse] WHERE Horse_SK = 0)
BEGIN
    SET IDENTITY_INSERT [dbo].[Dim_Horse] ON;
    INSERT INTO [dbo].[Dim_Horse] (Horse_SK, Bamei, SexCD, DelKubun)
    VALUES (0, N'Unknown / Unrecorded', '0', 1);
    SET IDENTITY_INSERT [dbo].[Dim_Horse] OFF;
END;
GO

-- Ensure all 11 Nonclustered Indexes exist
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'UQ_Dim_Horse_KettoNum')
    CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Horse_KettoNum ON [dbo].[Dim_Horse] (KettoNum) WHERE KettoNum IS NOT NULL;

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'UQ_Dim_Horse_HansyokuNum')
    CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Horse_HansyokuNum ON [dbo].[Dim_Horse] (HansyokuNum) WHERE HansyokuNum IS NOT NULL;

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Sire_HansyokuNum')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_Sire_HansyokuNum ON [dbo].[Dim_Horse] (Sire_HansyokuNum);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Dam_HansyokuNum')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_Dam_HansyokuNum ON [dbo].[Dim_Horse] (Dam_HansyokuNum);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BMS_HansyokuNum')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_BMS_HansyokuNum ON [dbo].[Dim_Horse] (BroodmareSire_HansyokuNum);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Sire_SK')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_Sire_SK ON [dbo].[Dim_Horse] (Sire_Horse_SK);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Dam_SK')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_Dam_SK ON [dbo].[Dim_Horse] (Dam_Horse_SK);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BroodmareSire_SK')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_BroodmareSire_SK ON [dbo].[Dim_Horse] (BroodmareSire_Horse_SK);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BreederCode')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_BreederCode ON [dbo].[Dim_Horse] (BreederCode) WHERE BreederCode IS NOT NULL;

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BanusiCode')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_BanusiCode ON [dbo].[Dim_Horse] (BanusiCode) WHERE BanusiCode IS NOT NULL;

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_SanchiName')
    CREATE NONCLUSTERED INDEX IX_Dim_Horse_SanchiName ON [dbo].[Dim_Horse] (SanchiName) WHERE SanchiName IS NOT NULL;
GO