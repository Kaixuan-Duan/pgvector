#ifndef HNSW_H
#define HNSW_H

#include "postgres.h"

#include "access/genam.h"
#include "access/parallel.h"
#include "lib/pairingheap.h"
#include "nodes/execnodes.h"
#include "port.h"				/* for random() */
#include "port/atomics.h"
#include "portability/instr_time.h"
#include "utils/relptr.h"
#include "utils/sampling.h"
#include "pgvector_compat.h"

#define HNSW_MAX_DIM 2000
#define HNSW_MAX_NNZ 1000

/* Support functions */
#define HNSW_DISTANCE_PROC 1
#define HNSW_NORM_PROC 2
#define HNSW_TYPE_INFO_PROC 3
#define HNSW_NORMALIZE_PROC 4

#define HNSW_VERSION	1
#define HNSW_VERSION_MULTI_LEGACY  2
#define HNSW_VERSION_MULTI  3
#define HnswIsMultiVersion(version) \
	((version) == HNSW_VERSION_MULTI_LEGACY || (version) == HNSW_VERSION_MULTI)
#define HNSW_MAGIC_NUMBER 0xA953A953
#define HNSW_PAGE_ID	0xFF90

/* Preserved page numbers */
#define HNSW_METAPAGE_BLKNO	0
#define HNSW_HEAD_BLKNO		1	/* first element page */

/* Must correspond to page numbers since page lock is used */
#define HNSW_UPDATE_LOCK 	0
#define HNSW_SCAN_LOCK		1

/* HNSW parameters */
#define HNSW_DEFAULT_M	16
#define HNSW_MIN_M	2
#define HNSW_MAX_M		100
#define HNSW_DEFAULT_EF_CONSTRUCTION	64
#define HNSW_MIN_EF_CONSTRUCTION	4
#define HNSW_MAX_EF_CONSTRUCTION		1000
#define HNSW_DEFAULT_EF_SEARCH	40
#define HNSW_MIN_EF_SEARCH		1
#define HNSW_MAX_EF_SEARCH		1000

/* Tuple types */
#define HNSW_ELEMENT_TUPLE_TYPE  1
#define HNSW_NEIGHBOR_TUPLE_TYPE 2

/* Make graph robust against non-HOT updates */
#define HNSW_HEAPTIDS 10

#define HNSW_UPDATE_ENTRY_GREATER 1
#define HNSW_UPDATE_ENTRY_ALWAYS 2

/* Build phases */
/* PROGRESS_CREATEIDX_SUBPHASE_INITIALIZE is 1 */
#define PROGRESS_HNSW_PHASE_LOAD		2

#define HNSW_MAX_SIZE (BLCKSZ - MAXALIGN(SizeOfPageHeaderData) - MAXALIGN(sizeof(HnswPageOpaqueData)) - sizeof(ItemIdData))
#define HNSW_TUPLE_ALLOC_SIZE BLCKSZ

#define HNSW_ELEMENT_TUPLE_SIZE(size)	MAXALIGN(offsetof(HnswElementTupleData, data) + (size))
#define HNSW_NEIGHBOR_TUPLE_SIZE(level, m)	MAXALIGN(offsetof(HnswNeighborTupleData, indextids) + ((level) + 2) * (m) * sizeof(ItemPointerData))

#define HNSW_NEIGHBOR_ARRAY_SIZE(lm)	(offsetof(HnswNeighborArray, items) + sizeof(HnswCandidate) * (lm))

#define HnswPageGetOpaque(page)	((HnswPageOpaque) PageGetSpecialPointer(page))
#define HnswPageGetMeta(page)	((HnswMetaPageData *) PageGetContents(page))
#define HnswPageGetMetaMulti(page) ((HnswMetaPageDataMulti *) PageGetContents(page))

#if PG_VERSION_NUM >= 150000
#define RandomDouble() pg_prng_double(&pg_global_prng_state)
#define SeedRandom(seed) pg_prng_seed(&pg_global_prng_state, seed)
#else
#define RandomDouble() (((double) random()) / MAX_RANDOM_VALUE)
#define SeedRandom(seed) srandom(seed)
#endif

#define HnswIsElementTuple(tup) ((tup)->type == HNSW_ELEMENT_TUPLE_TYPE)
#define HnswIsNeighborTuple(tup) ((tup)->type == HNSW_NEIGHBOR_TUPLE_TYPE)

/* 2 * M connections for ground layer */
#define HnswGetLayerM(m, layer) (layer == 0 ? (m) * 2 : (m))

/* Optimal ML from paper */
#define HnswGetMl(m) (1 / log(m))

/* Ensure fits on page and in uint8 */
#define HnswGetMaxLevel(m) Min(((BLCKSZ - MAXALIGN(SizeOfPageHeaderData) - MAXALIGN(sizeof(HnswPageOpaqueData)) - offsetof(HnswNeighborTupleData, indextids) - sizeof(ItemIdData)) / (sizeof(ItemPointerData)) / (m)) - 2, 255)

#define HnswGetSearchCandidate(membername, ptr) pairingheap_container(HnswSearchCandidate, membername, ptr)
#define HnswGetSearchCandidateConst(membername, ptr) pairingheap_const_container(HnswSearchCandidate, membername, ptr)

#define HnswGetValue(base, element) PointerGetDatum(HnswPtrAccess(base, (element)->value))

#if PG_VERSION_NUM < 140005
#define relptr_offset(rp) ((rp).relptr_off - 1)
#endif

/* Pointer macros */
#define HnswPtrAccess(base, hp) ((base) == NULL ? (hp).ptr : relptr_access(base, (hp).relptr))
#define HnswPtrStore(base, hp, value) ((base) == NULL ? (void) ((hp).ptr = (value)) : (void) relptr_store(base, (hp).relptr, value))
#define HnswPtrIsNull(base, hp) ((base) == NULL ? (hp).ptr == NULL : relptr_is_null((hp).relptr))
#define HnswPtrEqual(base, hp1, hp2) ((base) == NULL ? (hp1).ptr == (hp2).ptr : relptr_offset((hp1).relptr) == relptr_offset((hp2).relptr))

/* For code paths dedicated to each type */
#define HnswPtrPointer(hp) (hp).ptr
#define HnswPtrOffset(hp) relptr_offset((hp).relptr)

/* Variables */
extern int	hnsw_ef_search;
extern int	hnsw_iterative_scan;
extern int	hnsw_max_scan_tuples;
extern double hnsw_scan_mem_multiplier;
extern int	hnsw_lock_tranche_id;
extern bool hydex_vacuum_use_head_page;
extern bool hydex_lex_reuse_fetch;
extern int	hydex_build_mode;
extern int	hydex_memory_budget_mode;

typedef enum HnswIterativeScanMode
{
	HNSW_ITERATIVE_SCAN_OFF,
	HNSW_ITERATIVE_SCAN_RELAXED,
	HNSW_ITERATIVE_SCAN_STRICT
}			HnswIterativeScanMode;

typedef enum HydexBuildMode
{
	HYDEX_BUILD_COLUMN,
	HYDEX_BUILD_SHARED_WHOLE,
	HYDEX_BUILD_SHARED_SELECTIVE
}			HydexBuildMode;

typedef enum HydexBudgetMode
{
	HYDEX_BUDGET_FIXED,
	HYDEX_BUDGET_SHARED
}			HydexBudgetMode;

typedef struct HnswElementData HnswElementData;
typedef struct HnswNeighborArray HnswNeighborArray;

#define HnswPtrDeclare(type, relptrtype, ptrtype) \
	relptr_declare(type, relptrtype); \
	typedef union { type *ptr; relptrtype relptr; } ptrtype;

/* Pointers that can be absolute or relative */
/* Use char for DatumPtr so works with Pointer */
HnswPtrDeclare(HnswElementData, HnswElementRelptr, HnswElementPtr);
HnswPtrDeclare(HnswNeighborArray, HnswNeighborArrayRelptr, HnswNeighborArrayPtr);
HnswPtrDeclare(HnswNeighborArrayPtr, HnswNeighborsRelptr, HnswNeighborsPtr);
HnswPtrDeclare(char, DatumRelptr, DatumPtr);

struct HnswElementData
{
	HnswElementPtr next;
	ItemPointerData heaptids[HNSW_HEAPTIDS];
	uint8		heaptidsLength;
	uint8		level;
	uint8		deleted;
	uint8		version;
	uint32		hash;
	HnswNeighborsPtr neighbors;
	BlockNumber blkno;
	OffsetNumber offno;
	OffsetNumber neighborOffno;
	BlockNumber neighborPage;
	DatumPtr	value;
	LWLock		lock;
};

typedef HnswElementData * HnswElement;

typedef struct HnswCandidate
{
	HnswElementPtr element;
	float		distance;
	bool		closer;
}			HnswCandidate;

struct HnswNeighborArray
{
	int			length;
	bool		closerSet;
	HnswCandidate items[FLEXIBLE_ARRAY_MEMBER];
};

typedef struct HnswSearchCandidate
{
	pairingheap_node c_node;
	pairingheap_node w_node;
	HnswElementPtr element;
	double		distance;
}			HnswSearchCandidate;

/* HNSW index options */
typedef struct HnswOptions
{
	int32		vl_len_;		/* varlena header (do not touch directly!) */
	int			m;				/* number of connections */
	int			efConstruction; /* size of dynamic candidate list */


	// todo dkx
	/* new: two-graph build options; 0 means “not provided” */
	int   m1;
	int   efConstruction1;
	int   m2;
	int   efConstruction2;
}			HnswOptions;

typedef struct HnswGraph
{
	/* Graph state */
	slock_t		lock;
	HnswElementPtr head;
	double		indtuples;

	/* Entry state */
	LWLock		entryLock;
	LWLock		entryWaitLock;
	HnswElementPtr entryPoint;

	/* Allocations state */
	LWLock		allocatorLock;
	Size		memoryUsed;
	Size		memoryTotal;

	/* Slab pool state (parallel collaborative build) */
	int32		slabHead;
	Size		curSlabOff;
	int32		slabCount;
	int32		maxSlabs;

	/* Serial chunk estimation state */
	Size		chunkUsedEst;

	/* Build observability metrics */
	Size		peakMemory;
	int64		flushAtRow;
	int64		flushAtTuples;
	int64		diskInserts;

	/* Flushed state */
	LWLock		flushLock;
	bool		flushed;
}			HnswGraph;

typedef struct HnswShared
{
	/* Immutable state */
	Oid			heaprelid;
	Oid			indexrelid;
	bool		isconcurrent;
	bool		multiBuild;
	int			buildCol;
	double		progressBase;

	/* Worker progress */
	ConditionVariable workersdonecv;

	/* Mutex for mutable state */
	slock_t		mutex;

	/* Mutable state */
	int			nparticipantsdone;
	double		reltuples;
	HnswGraph	graphData;
}			HnswShared;

#define ParallelTableScanFromHnswShared(shared) \
	(ParallelTableScanDesc) ((char *) (shared) + BUFFERALIGN(sizeof(HnswShared)))

typedef struct HnswLeader
{
	ParallelContext *pcxt;
	int			nparticipanttuplesorts;
	HnswShared *hnswshared;
	Snapshot	snapshot;
	char	   *hnswarea;
}			HnswLeader;

typedef struct HnswSharedMulti
{
	/* Immutable state */
	Oid			heaprelid;
	Oid			indexrelid;
	bool		isconcurrent;
	int			nkeys;
	int			buildMode;
	int			budgetMode;

	/* Unified budget & slab pool configuration */
	Size		budgetTotal;
	Size		auxMemory;
	Size		slabSize;
	int32		numSlabs;

	/* Worker progress */
	ConditionVariable workersdonecv;
	slock_t		mutex;
	int			nparticipantsdone;
	double		reltuples;

	/* Separate hot atomic row counter onto its own cache line */
	char		pad_rows[PG_CACHE_LINE_SIZE];
	pg_atomic_uint64 rowsScanned;

	/* Unified budget & opposite-end slab pool lock and ledger */
	char		pad_budget[PG_CACHE_LINE_SIZE];
	LWLock		budgetLock;
	int32		lowSlabCursor;
	int32		highSlabCursor;
	int32		freeSlabHead;
	int32		freeSlabCount;
	Size		peakTotalMemory;

	/* Per-column graph states padded to avoid cross-graph false sharing */
	char		pad_graph0[PG_CACHE_LINE_SIZE];
	HnswGraph	graphs[1];
	char		pad_graph1[PG_CACHE_LINE_SIZE];
	HnswGraph	graph1;
}			HnswSharedMulti;

#define HnswSharedMultiGetGraph(shared, col) \
	((col) == 0 ? &(shared)->graphs[0] : &(shared)->graph1)

#define SlabNextFromHnswSharedMulti(shared) \
	((int32 *) ((char *) (shared) + BUFFERALIGN(sizeof(HnswSharedMulti))))

#define ParallelTableScanFromHnswSharedMulti(shared) \
	((ParallelTableScanDesc) ((char *) (shared) + \
		BUFFERALIGN(sizeof(HnswSharedMulti)) + \
		BUFFERALIGN(sizeof(int32) * (Size) (shared)->numSlabs)))

typedef struct HnswLeaderMulti
{
	ParallelContext *pcxt;
	int			nparticipants;
	HnswSharedMulti *hnswshared;
	Snapshot	snapshot;
	char	   *hnswarea;
}			HnswLeaderMulti;

typedef struct HnswAllocator
{
	void	   *(*alloc) (Size size, void *state);
	void	   *state;
}			HnswAllocator;

typedef struct HnswTypeInfo
{
	int			maxDimensions;
	void		(*checkValue) (Pointer v);
}			HnswTypeInfo;

typedef struct HnswSupport
{
	FmgrInfo   *procinfo;
	FmgrInfo   *normprocinfo;
	/* pgvector owns the function implementation; hydex caches only its OID. */
	Oid			normalizeproc;
	Oid			collation;
}			HnswSupport;

typedef struct HnswQuery
{
	Datum		value;
}			HnswQuery;

typedef struct HnswBuildState
{
	/* Info */
	Relation	heap;
	Relation	index;
	IndexInfo  *indexInfo;
	ForkNumber	forkNum;
	const		HnswTypeInfo *typeInfo;

	/* Settings */
	int			dimensions;
	int			m;
	int			efConstruction;

	/* Statistics */
	double		indtuples;
	double		reltuples;

	/* Support functions */
	HnswSupport support;

	/* Variables */
	HnswGraph	graphData;
	HnswGraph  *graph;
	double		ml;
	int			maxLevel;

	/* Memory */
	MemoryContext graphCtx;
	MemoryContext tmpCtx;
	HnswAllocator allocator;

	/* Parallel builds */
	int			col;
	HnswLeader *hnswleader;
	HnswShared *hnswshared;
	HnswSharedMulti *hnswsharedmulti;
	char	   *hnswarea;
}			HnswBuildState;

#define HYDEX_SCAN_BATCH_SIZE 128

typedef struct HydexBatchRow
{
	ItemPointerData tid;
	Datum		vals[2];
	bool		valid[2];
} HydexBatchRow;

typedef struct HnswBuildStateMulti
{
	/* 共享信息 */
	Relation	heap;
	Relation	index;
	IndexInfo  *indexInfo;
	ForkNumber	forkNum;

	/* 多列 */
	int			nkeys;
	HnswBuildState *cols;	/* [nkeys] */

	/* 协同构建模式、统一预算与观测统计 */
	int			buildMode;
	int			budgetMode;
	Size		budgetTotal;
	Size		auxMemory;
	Size		slabSize;
	Size		peakTotalMemory;
	int64		rowsScanned;
	int			heapScans;
	int			workersLaunched;

	/* 共享扫描回调临时上下文、微批缓冲与图上下文父节点 */
	MemoryContext graphParentCtx;
	MemoryContext callbackTmpCtx;
	MemoryContext batchCtx;
	HydexBatchRow *batchRows;
	int			batchCount;

	/* 并行协同构建状态 */
	HnswLeaderMulti *hnswleader;
	HnswSharedMulti *hnswshared;
	char	   *hnswarea;
} HnswBuildStateMulti;

typedef struct HnswMetaPageData
{
	uint32		magicNumber;
	uint32		version;
	uint32		dimensions;
	uint16		m;
	uint16		efConstruction;
	BlockNumber entryBlkno;
	OffsetNumber entryOffno;
	int16		entryLevel;
	BlockNumber insertPage;
}			HnswMetaPageData;

typedef struct HnswMetaPageDataMulti
{
	uint32      magicNumber;
	uint32      version;

	uint16      numGraphs;
	uint16      reserved;

	HnswMetaPageData graphs[2];

	/* v3 only: immutable head block of each column's page chain. */
	BlockNumber headPages[2];
} HnswMetaPageDataMulti;


typedef HnswMetaPageData * HnswMetaPage;
typedef HnswMetaPageDataMulti * HnswMetaPageMulti;

typedef struct HnswPageOpaqueData
{
	BlockNumber nextblkno;
	uint16		unused;
	uint16		page_id;		/* for identification of HNSW indexes */
}			HnswPageOpaqueData;

typedef HnswPageOpaqueData * HnswPageOpaque;

typedef struct HnswElementTupleData
{
	uint8		type;
	uint8		level;
	uint8		deleted;
	uint8		version;
	ItemPointerData heaptids[HNSW_HEAPTIDS];
	ItemPointerData neighbortid;
	uint16		unused;
	Vector		data;
}			HnswElementTupleData;

typedef HnswElementTupleData * HnswElementTuple;

typedef struct HnswNeighborTupleData
{
	uint8		type;
	uint8		version;
	uint16		count;
	ItemPointerData indextids[FLEXIBLE_ARRAY_MEMBER];
}			HnswNeighborTupleData;

typedef HnswNeighborTupleData * HnswNeighborTuple;

typedef union
{
	struct pointerhash_hash *pointers;
	struct offsethash_hash *offsets;
	struct tidhash_hash *tids;
}			visited_hash;

typedef union
{
	HnswElement element;
	ItemPointerData indextid;
}			HnswUnvisited;

typedef struct HnswScanOpaqueData
{
	const		HnswTypeInfo *typeInfo;
	bool		first;
	List	   *w;
	visited_hash v;
	pairingheap *discarded;
	HnswQuery	q;
	int			m;
	int64		tuples;
	double		previousDistance;
	Size		maxMemory;
	MemoryContext tmpCtx;

	/* Support functions */
	HnswSupport support;
}			HnswScanOpaqueData;

typedef HnswScanOpaqueData * HnswScanOpaque;


typedef struct HnswScanOpaqueDataMulti
{
	/* 多列 */
	int                 nkeys;      /* key 列数（不含 INCLUDE） */
	int                 col;        /* 当前选中的列（0-based），后续在 rescan 阶段设置 */
	HnswScanOpaqueData *cols;       /* [nkeys] */

	/* Scan-lifetime memory context captured in hnswbeginscanmulti */
	MemoryContext       scanCtx;

	/* 多 ORDER BY 字典序支持 */
	bool                orderby_inited;
	int                 norderbys;
	int                *orderby_cols;   /* [norderbys] 每个 ORDER BY key 对应的 index key col(0-based) */
	int                 drive_col;      /* driving 列：orderby_cols[0] */

	pairingheap        *tieheap;        /* 当前已关闭同距组的候选堆（按 d2.. 排） */
	double              current_d1;     /* 当前 tieheap 所属的 d1 值 */
	HnswSearchCandidate *next_sc;       /* 跨批同距边界预读项 x_next（位于 drive_col->tmpCtx） */
	int64               drive_batch_id; /* 主列候选批次号 */

	/* 扫描级复用回表上下文与元组槽（位于 scanCtx） */
	struct IndexFetchTableData *lex_fetch;
	TupleTableSlot     *lex_slot;

	/* 字典序扫描观测统计（DEBUG1） */
	int64               lex_fetch_inits;
	int64               lex_fetch_calls;
	int64               lex_dist_evals;
	int64               lex_tie_groups;
	int64               lex_cross_batch_groups;
	int64               lex_tie_cur_items;
	int64               lex_tie_max_items;
	Size                lex_tie_peak_bytes;
	instr_time          lex_tie_sort_time;
	instr_time          lex_heap_ops_time;
} HnswScanOpaqueDataMulti;

typedef HnswScanOpaqueDataMulti *HnswScanOpaqueMulti;

typedef struct HnswTieCandidate
{
	pairingheap_node     ph_node;
	ItemPointerData      tid;
	float8              *dists;   /* dists[0]=d1, dists[1]=d2,... */
} HnswTieCandidate;




typedef struct HnswVacuumState
{
	/* Info */
	Relation	index;
	IndexBulkDeleteResult *stats;
	IndexBulkDeleteCallback callback;
	void	   *callback_state;

	/* Settings */
	int			m;
	int			efConstruction;

	/* Support functions */
	HnswSupport support;

	/* Variables */
	struct tidhash_hash *deleted;
	BufferAccessStrategy bas;
	HnswNeighborTuple ntup;
	HnswElementData highestPoint;

	/* Memory */
	MemoryContext tmpCtx;
}			HnswVacuumState;

/* Methods */
int			HnswGetM(Relation index);
int			HnswGetMColumn(Relation index, int col);
int			HnswGetEfConstruction(Relation index);
int			HnswGetEfConstructionColumn(Relation index, int col);
FmgrInfo   *HnswOptionalProcInfo(Relation index, uint16 procnum);
FmgrInfo   *HnswOptionalProcInfoColumn(Relation index, int col, uint16 procnum);

void		HnswInitSupport(HnswSupport * support, Relation index);
void		HnswInitSupportColumn(HnswSupport *support, Relation index, int col);
Datum		HydexNormValue(HnswSupport *support, Datum value);
Buffer		HnswNewBuffer(Relation index, ForkNumber forkNum);
void		HnswInitPage(Buffer buf, Page page);
void		HydexInit(void);
List	   *HnswSearchLayer(char *base, HnswQuery * q, List *ep, int ef, int lc, Relation index, HnswSupport * support, int m, bool inserting, HnswElement skipElement, visited_hash * v, pairingheap **discarded, bool initVisited, int64 *tuples);
HnswElement HnswGetEntryPoint(Relation index);
HnswElement HnswGetEntryPointColumn(Relation index, int col);

BlockNumber HnswGetHeadBlockColumn(Relation index, int col);

void		HnswGetMetaPageInfo(Relation index, int *m, HnswElement * entryPoint);
void		HnswGetMetaPageInfoMulti(Relation index, int col, int *m, HnswElement *entryPoint);
void	   *HnswAlloc(HnswAllocator * allocator, Size size);
int			HnswComputeElementLevel(double ml, int maxLevel);
HnswElement HnswInitElementWithLevel(char *base, ItemPointer heaptid, int m, int level, HnswAllocator * alloc);
HnswElement HnswInitElement(char *base, ItemPointer tid, int m, double ml, int maxLevel, HnswAllocator * alloc);
HnswElement HnswInitElementFromBlock(BlockNumber blkno, OffsetNumber offno);
void		HnswFindElementNeighbors(char *base, HnswElement element, HnswElement entryPoint, Relation index, HnswSupport * support, int m, int efConstruction, bool existing);
HnswSearchCandidate *HnswEntryCandidate(char *base, HnswElement em, HnswQuery * q, Relation rel, HnswSupport * support, bool loadVec);
void		HnswUpdateMetaPage(Relation index, int updateEntry, HnswElement entryPoint, BlockNumber insertPage, ForkNumber forkNum, bool building);
void		HnswInitMetaPageColumn(Relation index, int col, HnswElement entryPoint,
								   BlockNumber headPage, BlockNumber insertPage, ForkNumber forkNum);
void		HnswUpdateMetaPageMulti(Relation index, int col, int updateEntry, HnswElement entryPoint, BlockNumber insertPage, ForkNumber forkNum, bool building);
void		HnswSetNeighborTuple(char *base, HnswNeighborTuple ntup, HnswElement e, int m);
void		HnswAddHeapTid(HnswElement element, ItemPointer heaptid);
HnswNeighborArray *HnswInitNeighborArray(int lm, HnswAllocator * allocator);
void		HnswInitNeighbors(char *base, HnswElement element, int m, HnswAllocator * alloc);
bool		HnswInsertTupleOnDisk(Relation index, HnswSupport * support, Datum value, ItemPointer heaptid, bool building);
bool		HnswInsertTupleOnDiskMulti(Relation index, HnswSupport *support, Datum value, ItemPointer heaptid, bool building, int col);

void		HnswUpdateNeighborsOnDisk(Relation index, HnswSupport * support, HnswElement e, int m, bool checkExisting, bool building);
void		HnswLoadElementFromTuple(HnswElement element, HnswElementTuple etup, bool loadHeaptids, bool loadVec);
void		HnswLoadElement(HnswElement element, double *distance, HnswQuery * q, Relation index, HnswSupport * support, bool loadVec, double *maxDistance);
bool		HnswFormIndexValue(Datum *out, Datum *values, bool *isnull, const HnswTypeInfo * typeInfo, HnswSupport * support);
void		HnswSetElementTuple(char *base, HnswElementTuple etup, HnswElement element);
void		HnswUpdateConnection(char *base, HnswNeighborArray * neighbors, HnswElement newElement, float distance, int lm, int *updateIdx, Relation index, HnswSupport * support);
bool		HnswLoadNeighborTids(HnswElement element, ItemPointerData *indextids, Relation index, int m, int lm, int lc);
void		HnswInitLockTranche(void);
const		HnswTypeInfo *HnswGetTypeInfo(Relation index);
const		HnswTypeInfo *HnswGetTypeInfoColumn(Relation index, int col);
PGDLLEXPORT void HnswParallelBuildMain(dsm_segment *seg, shm_toc *toc);

/* Index access methods */
IndexBuildResult *hnswbuild(Relation heap, Relation index, IndexInfo *indexInfo);
IndexBuildResult *hnswbuildmulti(Relation heap, Relation index, IndexInfo *indexInfo);
IndexBuildResult *hnswbuild_dispatch(Relation heap, Relation index, IndexInfo *indexInfo);


void		hnswbuildempty(Relation index);
void		hnswbuildemptymulti(Relation index);
void		hnswbuildempty_dispatch(Relation index);

bool		hnswinsert(Relation index, Datum *values, bool *isnull, ItemPointer heap_tid, Relation heap, IndexUniqueCheck checkUnique
#if PG_VERSION_NUM >= 140000
					   ,bool indexUnchanged
#endif
					   ,IndexInfo *indexInfo
);
bool		hnswinsertmulti(Relation index, Datum *values, bool *isnull, ItemPointer heap_tid, Relation heap, IndexUniqueCheck checkUnique
#if PG_VERSION_NUM >= 140000
					   ,bool indexUnchanged
#endif
					   ,IndexInfo *indexInfo
);
bool		hnswinsert_dispatch(Relation index, Datum *values, bool *isnull, ItemPointer heap_tid, Relation heap, IndexUniqueCheck checkUnique
#if PG_VERSION_NUM >= 140000
					   ,bool indexUnchanged
#endif
					   ,IndexInfo *indexInfo
);

IndexBulkDeleteResult *hnswbulkdelete(IndexVacuumInfo *info, IndexBulkDeleteResult *stats, IndexBulkDeleteCallback callback, void *callback_state);
IndexBulkDeleteResult *hnswbulkdeletemulti(IndexVacuumInfo *info, IndexBulkDeleteResult *stats, IndexBulkDeleteCallback callback, void *callback_state);
IndexBulkDeleteResult *hnswbulkdelete_dispatch(IndexVacuumInfo *info, IndexBulkDeleteResult *stats, IndexBulkDeleteCallback callback, void *callback_state);

IndexBulkDeleteResult *hnswvacuumcleanup(IndexVacuumInfo *info, IndexBulkDeleteResult *stats);
IndexBulkDeleteResult *hnswvacuumcleanupmulti(IndexVacuumInfo *info, IndexBulkDeleteResult *stats);
IndexBulkDeleteResult *hnswvacuumcleanup_dispatch(IndexVacuumInfo *info, IndexBulkDeleteResult *stats);

IndexScanDesc hnswbeginscan(Relation index, int nkeys, int norderbys);
IndexScanDesc hnswbeginscanmulti(Relation index, int nkeys, int norderbys);
IndexScanDesc hnswbeginscan_dispatch(Relation index, int nkeys, int norderbys);

void		hnswrescan(IndexScanDesc scan, ScanKey keys, int nkeys, ScanKey orderbys, int norderbys);
void		hnswrescanmulti(IndexScanDesc scan, ScanKey keys, int nkeys, ScanKey orderbys, int norderbys);
void		hnswrescan_dispatch(IndexScanDesc scan, ScanKey keys, int nkeys, ScanKey orderbys, int norderbys);

bool		hnswgettuple(IndexScanDesc scan, ScanDirection dir);
bool		hnswgettuplemulti(IndexScanDesc scan, ScanDirection dir);
bool		hnswgettuple_dispatch(IndexScanDesc scan, ScanDirection dir);

void		hnswendscan(IndexScanDesc scan);
void		hnswendscanmulti(IndexScanDesc scan);
void		hnswendscan_dispatch(IndexScanDesc scan);


static inline HnswNeighborArray *
HnswGetNeighbors(char *base, HnswElement element, int lc)
{
	HnswNeighborArrayPtr *neighborList = HnswPtrAccess(base, element->neighbors);

	Assert(element->level >= lc);

	return HnswPtrAccess(base, neighborList[lc]);
}

/* Hash tables */
typedef struct TidHashEntry
{
	ItemPointerData tid;
	char		status;
}			TidHashEntry;

#define SH_PREFIX tidhash
#define SH_ELEMENT_TYPE TidHashEntry
#define SH_KEY_TYPE ItemPointerData
#define SH_SCOPE extern
#define SH_DECLARE
#include "lib/simplehash.h"

typedef struct PointerHashEntry
{
	uintptr_t	ptr;
	char		status;
}			PointerHashEntry;

#define SH_PREFIX pointerhash
#define SH_ELEMENT_TYPE PointerHashEntry
#define SH_KEY_TYPE uintptr_t
#define SH_SCOPE extern
#define SH_DECLARE
#include "lib/simplehash.h"

typedef struct OffsetHashEntry
{
	Size		offset;
	char		status;
}			OffsetHashEntry;

#define SH_PREFIX offsethash
#define SH_ELEMENT_TYPE OffsetHashEntry
#define SH_KEY_TYPE Size
#define SH_SCOPE extern
#define SH_DECLARE
#include "lib/simplehash.h"

#endif
