# 硕士学位论文文献综述

**文献综述题目：** 面向多向量列混合检索的HNSW索引构建与优化研究

---

## 目  录

- 一、向量近似最近邻搜索技术
- 二、HNSW索引结构及其优化方法
- 三、多向量列存储管理与混合检索融合
- 四、向量数据库系统与查询优化集成
- 参考文献

---

## 一、向量近似最近邻搜索技术

随着深度学习与表示学习技术的飞速发展，将图像、文本、音频等非结构化数据映射为高维向量嵌入已成为人工智能应用的基础范式。在此背景下，如何在海量高维向量数据中快速检索与查询向量最相似的近邻，即近似最近邻搜索问题，成为向量数据库系统面临的核心技术挑战。近年来，学术界与工业界围绕近似最近邻搜索技术开展了大量研究，形成了以基于图、基于量化、基于哈希和基于树为代表的多种技术路线[1][2]。

基于图的索引方法因在查询速度与召回率之间的优异平衡而成为当前最为主流的技术路线。HNSW（Hierarchical Navigable Small World）算法[3]受跳表数据结构启发，通过构建多层级的可导航小世界图实现高效近似最近邻搜索。在该结构中，顶层图包含少量长距离边以实现快速跳转，底层图则包含大量短距离边以保证搜索精度，查询时从顶层入口节点出发，逐层向下执行贪心搜索，最终在底层图中定位最近邻候选。HNSW在多个公开基准数据集上展现出优于此前所有算法（包括基于量化与基于哈希的方法）的查询性能，并在高维空间中保持了良好的召回率。NSW算法[4]作为HNSW的前驱工作，首次将可导航小世界图结构引入近似最近邻搜索领域，HNSW在其基础上增加了层级化结构从而显著降低了查询的对数复杂度。NSG（Navigating Spreading-out Graph）[5]从图构建策略角度提出改进，通过构建具有更强扩展性的导航图结构，在保证搜索精度的情况下控制了图索引的出度与存储开销。DiskANN[6]则针对大规模数据集超出内存容量的实际场景，设计了对SSD友好的图索引布局与I/O优化策略，使得基于图的索引方法能够在十亿级向量数据集上以单机方式高效运行。

基于量化的索引方法通过将高维向量空间压缩为紧凑编码来实现高效的近似检索。乘积量化[7]将高维向量空间分解为多个低维子空间的笛卡尔积，在每个子空间内独立执行向量量化，从而将原始向量的存储需求降低数个数量级，同时支持在压缩域内的快速距离近似计算。标量量化将浮点向量直接转换为整数表示，以较小精度损失换取更高的压缩比和更快的计算速度。基于量化的方法通常与倒排索引结构结合使用，FAISS[8][9]作为Meta公司开源的近似最近邻搜索工具库，对IVFPQ等一系列基于量化的索引方法进行了高效实现，并在工业界得到了极为广泛的应用。

基于哈希的索引方法以局部敏感哈希为代表，通过随机投影族将相似向量以高概率映射到相同的哈希桶中。局部敏感哈希具有理论上的亚线性查询时间保证，但在实践中通常需要维护较多的哈希表才能达到与基于图方法相当的召回率，导致其在高维场景下的实用性受到限制。基于树的索引方法如KD-Tree、Annoy等通过递归将向量空间划分为子区域来组织数据，在低维空间中表现良好，但在高维空间中因维度灾难现象而性能退化严重，已逐渐被基于图和基于量化的方法所取代。

近年来，稀疏向量检索因其在精确关键词匹配上的优势重新受到关注。SPLADE[10]通过预训练语言模型生成可学习的稀疏向量表示，融合了稠密向量的语义理解能力与稀疏向量的精确匹配特性，在信息检索评测中表现出色。在实际应用中，稠密向量与稀疏向量的互补性催生了混合检索的需求，即同时使用两种向量表示进行检索并对结果进行融合排序。

综合来看，HNSW算法凭借其优异的查询性能、良好的可扩展性和坚实的理论保证，已成为当前工业界和学术界应用最广泛的向量索引算法。然而，现有HNSW实现均以单向量列为基本索引单元进行设计，面对同一数据对象具备多个向量表示的实际业务需求，如何扩展HNSW索引结构以支持多向量列的统一管理，成为亟需解决的技术问题。

## 二、HNSW索引结构及其优化方法

HNSW算法自2016年提出以来，学术界围绕其索引结构优化开展了系统深入的研究工作。HNSW的核心数据结构由多层有向图组成，每层图中的节点通过一组有向边与邻近节点相连。构建过程中，每个新插入元素的层级由一个指数衰减的随机函数确定，随后从顶层入口节点开始逐层向下搜索该元素在各层的近邻候选，并通过启发式邻居选择策略确定最终连接关系。该策略在保证图连通性的同时避免了冗余连接，是HNSW索引质量的关键保证[3]。

在HNSW索引构建优化方面，并行构建是提升大规模数据场景下构建效率的重要手段。pgvector[11]作为PostgreSQL生态中最流行的向量扩展，在0.8.0版本中对HNSW索引的构建过程进行了多项优化，包括利用PostgreSQL的并行基础设施实现多进程协同构建，支持内存-磁盘混合存储以突破单机内存限制，以及通过Generation-based内存上下文管理降低构建过程中的内存碎片开销。刘凤山[12]在其硕士论文中针对HNSW在大规模删除场景下搜索结果不足的问题，提出了基于邻居交换的节点删除算法，并在微信SimSvr分布式向量检索引擎中验证了方法的有效性。该工作还探索了HNSW与IVF的混合索引方案，通过聚类预处理将大规模数据集划分为子集并分别构建HNSW图，显著降低了构建时间。

在查询优化方面，迭代式扫描（Iterative Scan）策略允许HNSW在返回预设数量的Top-K结果后继续扫描以发现更多候选，从而在召回率与查询延迟之间提供灵活的权衡。pgvector 0.8.0实现了此策略，并通过GUC参数允许用户在查询时动态调整候选集大小（ef_search参数）和迭代扫描模式[11]。在内存管理方面，基于指针压缩技术（如使用相对偏移量替代绝对指针）可以有效减少图索引在内存中的占用，使得更大的图结构能够在有限的内存中存放，这对于大规模生产部署具有重要价值[5][6]。

在索引参数调优方面，HNSW的两个核心参数——每层邻居数量m和构建时候选集大小efConstruction——对索引质量和构建时间有直接影响。较大的m值产生更稠密的图结构，通常带来更高的查询召回率但增加内存占用和构建开销；较大的efConstruction值使构建阶段的邻居搜索更彻底，提升图质量但延长构建时间。如何在特定应用场景下选择最优的参数组合，目前仍主要依赖经验调优和基准测试，缺乏自适应的参数优化方法。此外，王可等[13]揭示了HNSW在批量插入相似向量时因过度剪枝导致召回率下降的问题，提出了基于图结构局部自适应调整的细粒度剪枝策略，在公开数据集上实现了召回率的显著提升。

尽管HNSW在单向量列场景下的索引构建和查询优化已相当成熟，现有研究工作几乎全部围绕单向量列展开，未能涉及多向量列的图结构组织与管理问题。当一张数据表需要为多个向量列维护独立的HNSW图时，如何设计统一的元数据结构以管理多图的生命周期，如何在保持向后兼容的前提下扩展索引访问方法的所有核心操作，以及如何实现仅需单次堆表扫描的多图并行构建，均构成了多向量列HNSW索引优化的重要研究方向。

## 三、多向量列存储管理与混合检索融合

多向量列的管理需求源于实际业务场景中同一实体具有多种向量表示这一基本事实。在电商平台中，商品既需要基于产品图片提取视觉特征向量，也需要基于产品描述文本提取语义特征向量；在智能客服系统中，一条用户问询既需要稠密向量模型的语义表示，也需要稀疏向量模型的关键词级表示以增强精确匹配能力[14][15]。这些场景共同指向一个核心技术问题：如何在统一的数据结构中高效管理多个向量列并支持跨列检索。

当前主流向量数据库系统在多向量列管理方面存在明显局限。pgvector 0.8.0的HNSW索引仅支持对单一向量列建立索引，若需管理两个向量列，用户只能分别为每列创建独立的HNSW索引，这不仅造成元数据和页管理的重复开销，更使得跨列联合查询无法在数据库内部完成高效的处理[11]。Milvus从2.4版本开始支持多向量字段，允许在一个集合中定义多个向量字段并在查询时进行融合排序，但其内部实现为每个向量列单独创建索引结构，而非在单一索引中统一管理[16][17]。宋子文等[1]在对向量数据库近似最近邻搜索技术的系统综述中指出，多向量列的索引统一管理与跨列混合查询优化是当前向量数据库领域亟待突破的关键技术方向。

混合检索融合算法是实现跨多列检索结果整合的核心技术。倒数排序融合（Reciprocal Rank Fusion, RRF）由Cormack等人[18]于2009年在SIGIR会议上提出，其核心思想是基于候选在各路检索列表中的排序位置而非原始得分来计算融合得分：score = Σ w_i / (k + rank_i)，其中k为平滑常数（通常取值为60），rank_i为候选在第i路检索中的排名。与加权求和等基于原始得分的方法相比，RRF完全不依赖不同检索信号之间的得分分布对齐，天然适合异构向量列之间的结果融合，在实践中展现出优异的鲁棒性和零样本泛化能力。

Bruch等人[19]对混合检索中的融合函数进行了系统分析，比较了凸组合与RRF两种主流策略在不同数据集上的表现。研究指出，尽管凸组合在具有少量标注样本时可以学习到更优的融合权重并取得更好的检索效果，RRF在零样本条件下以其无需调参的即插即用特性成为混合检索的首选融合策略。Elasticsearch从8.8版本（2023年发布）开始原生支持RRF作为BM25关键词检索与kNN向量检索的融合排序方法，进一步推动了RRF在工业界的广泛采纳[15]。

在实际数据库系统中实现高效的RRF混合检索面临若干关键挑战。首先，传统RRF实现通常需要预先获取各路检索的全部Top-K候选再执行融合计算，在处理大规模候选集时面临显著的内存压力和计算开销，缺乏有效的增量计算与剪枝策略。其次，RRF算法的执行通常以应用层后处理方式完成，候选结果需要先传出数据库再处理，阻断了查询优化器的全链路优化能力。Pan等人[15]在其向量数据库管理系统综述中指出，将混合检索融合计算下推到数据库引擎内部执行，并实现与查询优化器和索引结构的深度协同，是提升混合检索效率的重要研究方向。

此外，稀疏向量与稠密向量的混合检索也获得了广泛关注。SPLADE[10]将BERT类模型与稀疏表示相结合，通过对数饱和函数和FLOPS正则化学习词项级的重要性权重，生成的稀疏向量既保留了精确关键词匹配的优势，又融入了语义级别的泛化能力。Cohere的Embed v3模型同时输出稠密向量和类ColBERT的多向量表示，在检索阶段使用多向量匹配后融合，实现了更细粒度的语义对齐。然而，这些方法的多向量管理逻辑均在应用层或模型服务层实现，数据库层面缺乏原生的统一存储与检索支持。如何在数据库引擎内部实现多向量列的统一存储管理，并原生支持不同向量类型（稠密、稀疏、半精度、比特等）之间的混合检索融合，是推动向量数据库技术演进的关键问题。

## 四、向量数据库系统与查询优化集成

向量数据库管理系统近年来经历了从专用系统到数据库扩展的快速演进。Pan等人[15]在VLDB Journal发表的综述中，将现有向量数据库系统归纳为原生系统与扩展系统两大类。原生系统以Milvus[16]为代表，作为Zilliz公司开发的开源云原生向量数据库，Milvus支持HNSW、IVF、DiskANN等多种索引类型，采用计算存储分离的四层架构（接入层、协调层、工作节点层、存储层），通过日志即数据的设计理念实现了良好的可演进性和弹性扩展能力。Manu[17]（即Milvus 2.0）进一步在架构层面引入了增量一致性模型和MVCC多版本并发控制，在分布式向量检索场景中展现出显著的性能优势与应用价值。Qdrant、Weaviate和Pinecone等系统也分别从高性能单机检索、内置混合搜索和全托管云服务等角度对向量数据库进行了差异化定位。

扩展系统则以pgvector[11]最具代表性和影响力。pgvector是PostgreSQL生态中下载量最大、社区最活跃的向量扩展，支持向量、半精度向量、稀疏向量和比特向量四种数据类型，提供IVFFlat和HNSW两种索引访问方法。pgvector的出现使得大量已运行PostgreSQL的企业无需部署额外的专用向量数据库，即可在现有数据库基础设施中获得向量检索能力，大幅降低了向量数据库的采用门槛。pgvecto.rs[20]是另一个值得关注的PostgreSQL向量扩展，它基于Rust语言和PGRX框架开发，利用Rust的内存安全性和高性能特性提供向量检索能力，在部分向量检索基准测试中展现出优于pgvector的单机查询性能。

PostgreSQL为扩展开发提供了丰富且稳定的接口体系。索引访问方法接口允许开发者通过实现构建、插入、扫描、删除、清理和代价估算等核心回调函数，在PostgreSQL中注册完全自定义的索引类型，pgvector的HNSW索引正是基于这一机制实现[21]。CustomScan与CustomPath接口则允许扩展定义自定义的扫描路径与执行器，通过规划器钩子函数可以在查询优化的路径生成阶段注入自定义执行路径，并在执行阶段按自定义逻辑产生元组。这些接口在多个PostgreSQL大版本中保持向后兼容，为在数据库引擎内部实现自定义检索语义提供了坚实的工程基础[22]。

将新型检索算法与数据库查询优化器深度集成，是实现高效混合检索的关键技术路线。传统的向量检索优化多集中于索引结构的微观层面，而较少涉及与查询优化器的协同设计。李国良等[23]在基于机器学习的数据库技术综述中系统总结了数据库优化技术从启发式规则到学习型优化的演进路径，指出将学习型方法与数据库系统内核深度耦合是提升系统智能化水平的核心策略。在向量检索与数据库查询优化器的集成实践方面，pgvector[11]通过PostgreSQL的索引访问方法接口和CustomScan机制，证明了在关系型数据库引擎内部实现专用向量索引扫描路径并将其纳入基于代价的查询优化的可行性。

在混合检索场景下，查询语义的透明集成是提升用户体验的关键。理想的混合检索系统应允许用户通过标准SQL语法（如ORDER BY子句）表达跨多列的融合检索需求，同时由系统在底层自动完成索引选择、多路检索执行和结果融合优化的全流程。实现这一目标需要利用PostgreSQL的规划器钩子机制在查询优化阶段自动识别用户的混合检索意图，通过路径改写将函数的语义转换为自定义扫描路径的执行计划，并在表达式树层面完成函数调用的等效替换以避免重复计算。现有系统在这一方向上尚无成熟的工业级实现，构成了本课题研究的重要技术推动力。

向量数据库技术正处于从功能可用向性能卓越演进的关键阶段。未来，随着多模态大模型和多向量表示技术的进一步发展，向量数据库系统需要在多向量列统一存储管理、数据库内混合检索融合计算和查询优化器深度协同三个方面取得突破，以支撑日益复杂的多模态数据检索需求。本课题正是立足于这一技术前沿，围绕多向量列HNSW索引的统一构建与混合检索优化开展系统研究。

---

## 参考文献

[1] 宋子文, 王斌, 张喜瑞, 赵世豪, 杨晓春. 向量数据库中近似最近邻搜索关键技术综述[J]. 软件学报, 2026, 37(3): 971-1005.

[2] 李国良, 周煊赫, 孙佶, 余翔, 袁海涛, 刘佳斌, 韩越. 基于机器学习的数据库技术综述[J]. 计算机学报, 2020, 43(11): 2019-2049.

[3] Malkov Y A, Yashunin D A. Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2018, 42(4): 824-836.

[4] Malkov Y, Ponomarenko A, Logvinov A, et al. Approximate nearest neighbor algorithm based on navigable small world graphs[J]. Information Systems, 2014, 45: 61-68.

[5] Fu C, Xiang C, Wang C, et al. Fast approximate nearest neighbor search with the navigating spreading-out graph[J]. Proceedings of the VLDB Endowment, 2019, 12(5): 461-474.

[6] Subramanya S J, Devvrit F, Simhadri H V, et al. DiskANN: Fast accurate billion-point nearest neighbor search on a single node[C]. Advances in Neural Information Processing Systems, 2019, 32.

[7] Jégou H, Douze M, Schmid C. Product quantization for nearest neighbor search[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2010, 33(1): 117-128.

[8] Johnson J, Douze M, Jégou H. Billion-scale similarity search with GPUs[J]. IEEE Transactions on Big Data, 2019, 7(3): 535-547.

[9] Douze M, Guzhva A, Deng C, et al. The Faiss library[J]. arXiv preprint arXiv:2401.08281, 2024.

[10] Formal T, Piwowarski B, Clinchant S. SPLADE: Sparse lexical and expansion model for first stage ranking[C]. Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information Retrieval, 2021: 2288-2292.

[11] Kane A, et al. pgvector: Open-source vector similarity search for Postgres[EB/OL]. https://github.com/pgvector/pgvector, 2021-2024.

[12] 刘凤山. 近似最近邻搜索算法研究与应用[D]. 南京: 南京大学, 2021.

[13] 王可, 胡思劼, 胡卉芪, 等. 面向批量更新的向量索引召回率优化[J]. 软件学报, 2026, 37(3).

[14] 中国通信标准化协会. T/CCSA 573-2024 向量数据库技术要求[S]. 北京: 中国通信标准化协会, 2024.

[15] Pan J J, Wang J, Li G L. Survey of vector database management systems[J]. The VLDB Journal, 2024, 33(5): 1591-1615.

[16] Wang J, Yi X, Guo R, et al. Milvus: A purpose-built vector data management system[C]. Proceedings of the 2021 International Conference on Management of Data, 2021: 2614-2627.

[17] Guo R, Luan X, Xiang L, et al. Manu: A cloud native vector database management system[J]. Proceedings of the VLDB Endowment, 2022, 15(12): 3548-3561.

[18] Cormack G V, Clarke C L A, Buettcher S. Reciprocal rank fusion outperforms condorcet and individual rank learning methods[C]. Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval, 2009: 758-759.

[19] Bruch S, Gai S, Ingber A. An analysis of fusion functions for hybrid retrieval[J]. ACM Transactions on Information Systems, 2023, 42(1): 1-29.

[20] TensorCharts. pgvecto.rs: Scalable, low-latency and hybrid search for PostgreSQL[EB/OL]. https://github.com/tensorchord/pgvecto.rs, 2023-2024.

[21] PostgreSQL Global Development Group. PostgreSQL 17 Documentation: Chapter 64. Index Access Method Interface Definition[EB/OL]. https://www.postgresql.org/docs/17/indexam.html, 2024.

[22] PostgreSQL Global Development Group. PostgreSQL 17 Documentation: Chapter 63. Writing a Custom Scan Provider[EB/OL]. https://www.postgresql.org/docs/17/custom-scan.html, 2024.

[23] 彭智勇, 彭煜玮. PostgreSQL数据库内核分析[M]. 北京: 机械工业出版社, 2012.

---

*文献综述撰写日期：2026年6月*
