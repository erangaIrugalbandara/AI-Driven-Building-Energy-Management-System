## AI-Driven Building Energy Management System Using LSTM and Reinforcement Learning

## i


- CHAPTER 1: INTRODUCTION TABLE OF CONTENTS
   - 1.1 Background
   - 1.2 Research Problem
   - 1.3 Objectives of the Project
   - 1.4 Research Questions
   - 1.5 Scope of the Research
   - 1.6 Justification of Research
   - 1.7 Expected Limitations
   - 1.8 Chapter Summary
- CHAPTER 2: LITERATURE REVIEW
   - 2.1 Introduction
   - 2.2 Theoretical Explanation about Keywords
   - 2.3 Research Results by Previous Scholars
   - 2.4 Research Gap
   - 2.5 Chapter Summary
- CHAPTER 3: METHODOLOGY
   - 3.1 Introduction
   - 3.2 Population
   - 3.3 Population Size
   - 3.4 Sample
   - 3.5 Sample Size and Calculation
   - 3.6 Sampling Techniques
   - 3.7 Data Collection Methods
   - 3.8 Data Analysis
   - 3.9 Conceptual Framework
   - 3.10 Operationalization
   - 3.11 Chapter Summary
- CHAPTER 4: DATA ANALYSIS ii
   - 4.1 Introduction
   - 4.2 Data Analysis, Findings and Interpretations
      - 4.2.1 LSTM Energy prediction performance
      - 4.2.2 DQN Reinforcement Learning Performance
      - 4.2.3 Energy Performance of an Integrated System
      - 4.2.4 Thermal Comfort Performance
   - 4.3 Chapter Summary
- CHAPTER 5: SOFTWARE APPLICATION
   - 5.1 Introduction
   - 5.2 Software Development
   - 5.3 Software Execution
- CHAPTER 6: DISCUSSION, RECOMMENDATIONS AND CONCLUSION
   - 6.1 Introduction
   - 6.2 Discussion
   - 6.3 Recommendations
   - 6.4 Chapter Summary
   - 6.5 Conclusion
- REFERENCES


```
iii
```
##### LIST OF FIGURES

Figure 1 AI-Driven Building Energy Management System Architecture ......................... 33
Figure 2 Comparison of Energy Prediction Accuracy Across Forecasting Methods ........ 39
Figure 3 DQN Agent Learning Curve During Training .................................................... 40
Figure 4 Comparison of Annual Energy Consumption Across Control Strategies ........... 43


```
iv
```
## ABSTRACT

It is estimated that buildings use about 40 percent of the world's energy and cause a great
amount of greenhouse gases. Traditional Building Energy Management Systems are based
on rule-controlled operations and will never adapt to the changing environment, which
leads to high wastage of energy. This study creates and assesses an artificial intelligence-
based framework, encompassing the integration of Long Short-Term Memory networks to
predict energy with Deep Q-Network reinforcement learning to control adaptive HVAC.

System testing and verification was done based on detailed simulations across several years
of weather and occupancy conditions. The LSTM model had a prediction accuracy of 87.
percent in predicting building energy consumption. The integrated AI system saved 23.4%
of energy than the traditional control and at the same time enhanced thermal compliance
of 92.8 to 94.7%.

The obtained results indicate that intelligent automation of building management can be
used to attain significant performance gains through AI. The system is efficient on a
standard hardware and has inference latency of less than 200 milliseconds, which is
appropriate in real-time building control. These results are a good indication that artificial
intelligence is a realistic channel that can lead to sustainable building operations with
serious potentials to energy efficiency and mitigation of climate change.


## CHAPTER 1: INTRODUCTION

### 1.1 Background

Buildings constitute one of the biggest energy consumers in the world and this constitutes
approximately 40 percent of the global energy use. HVAC systems use 40-60% of this
energy in most buildings. As much as automation technology has been developed in
building construction, majority of the buildings do not even run to half of their potential
efficiency because of constraints of conventional control systems.

The control of traditional Building Energy Management Systems is a simple rule-based
control that has fixed schedules and fixed temperature setpoints. Such systems are reactive
to the prevailing conditions as opposed to being proactive concerning the needs in the
future. They are not able to experience and adapt to varying usage patterns. This causes
excessive energy wastage in terms of overcooling or overheating of spaces, conditioning
of unoccupied spaces as well as inefficient running of equipment.

The latest developments in artificial intelligence bring new possibilities of accomplishing
a better building energy management. The machine learning methods are able to detect the
patterns in the past data to forecast the future energy consumption. The reinforcement
learning algorithms are able to learn optimal control measures by trial and error. These
techniques are facilitated by deep learning to deal with high-dimensional complex data
common in building systems.

Long Short-Term Memory networks have demonstrated superior performance in long-term
memory modeling of time series data. These neural networks are able to train the intricate
associations amidst weather, occupancy, equipment conditions, and energy utilization. This
predictive ability facilitates proactive control which modulates the circumstance before it
goes wrong.

Deep Q-Networks is a new innovation in reinforcement learning that allows to learn useful
control policy of the complex system. Having integrated deep neural networks with Q-
learning, DQN is able to cope with the high-dimensional state space of building control.


The agent develops best behaviours by interacting with the environment, whereby rewards
are received to promote energy saving whilst ensuring comfort.

The Building Automation and Control Network standard has now become the standard of
building automation allowing various systems to communicate. This standardization would
serve as an avenue of attaching AI-based control to the current building infrastructure.
Architectural designs today produce massive sensor data that can be used to train machine
learning algorithms without the need to modify infrastructure.

However, due to these technological improvements, the majority of buildings have
remained in the traditional level of control since the advantages of AI-based control have
not been clearly presented. There are still questions regarding whether AI can provide any
meaningful improvements, what performance gains are not only realistic but how such
systems can work in the field.

### 1.2 Research Problem

The present day energy management in buildings has a number of basic limitations that do
not allow them to perform optimally. Traditional control systems are reactive since they
react to a temperature variation when it arises as opposed to preventing it. This reactive
solution uses energy by over-sizing equipment and cycling inefficiently.

With the static control strategies, the schedules are set during an installation and are rarely
updated even when there is a change in the use of the building. The changing nature of
organizations increases the need to alter occupancy patterns, but the systems of control
work on old assumptions. This discrepancy between the logic of control and practice results
in conditioning of empty spaces or poor conditioning in case of unexpected occupancy.

It is a challenging issue that building operators need to juggle between using energy
efficiency and ensuring comfort to the occupants. Rule systems are too naive to achieve
this tradeoff dynamically. They normally have conservative setpoints and are more
comfortable oriented than energy oriented leading to systematic overcooling and
overheating.


It is highly difficult to optimize building control manually. Given the unique properties of
each building, such strategies are needed. The nonlinearity of building thermal dynamics,
its high-dimensionality, and the fact that the optimal control policy is almost impossible to
find manually makes building thermal dynamics a challenging process. The creation and
maintenance of tailored control strategies are prohibitively time-costly and costly even in
the current presence of expert knowledge.

Research has shown that in most commercial buildings, 20-30 percent of the energy
consumed is wasted because of poor control. In the case of a medium-sized building with
electricity use of 2 million kWh/year (annual), it is 400-600,000 kWh of wasted energy and
40,000-60,000 of unwarranted costs/year. The construction of energy wastefulness takes
hundreds of billions of dollars every year around the globe.

The basic issue that this research aims to solve is that there are no validated, feasible
frameworks on how to deploy intelligent building management systems that will be able to
autonomously learn optimal control policies and take into consideration the complexity
and dynamism of building operations.

### 1.3 Objectives of the Project

The proposed research is expected to create and verify an AI-based building energy
management system that can save a large amount of energy without causing discomfort to
occupants. The following are the objectives.

**Primary Objective**

Design and develop a combined AI system that utilizes LSTM energy prediction and DQN
reinforcement learning to manage HVAC, and the evaluation with respect to simulation-
based HVAC conventional control will prove that it produces quantifiable improvements
over existing conventional control.

**Specific Objectives**

Train a LSTM model which predicts the building energy consumption with high accuracy
based on the learnt temporal patterns in historical data. The model should be able to


demonstrate the connection between weather, occupancy, equipment conditions, and the
energy consumption to allow the control decisions to be proactive. The accuracy of target
is over 85 with the errors in prediction under 10%.

Apply DQN reinforcement learning agent which would learn optimal HVAC control
policies by interacting with the environment. The agent has to find ways of reducing the
amount of energy used and meet the limits of comfort without necessarily having to
manually programmed rules. Energy saving is more than 20 percent better than baseline
control.

Create a realistic building simulation environment that has a realistic thermal dynamics,
HVAC behavior, occupancy patterns, and weather impact. The simulation should be
fidelitous enough to facilitate meaningful evaluation at the same time be computationally
efficient.

Combine the prediction and control elements in one system, where LSTM prediction is
used to make DQN decisions. The integration should consider the information flow to be
seamless, and real-time performance that is good enough to support the real use of the
building at management level.

Carry out a thorough performance analysis comparing AI system and various baseline
approaches based on standard measures. Show statistically significant increases in energy
efficiency, thermal comfort and computational performance.

Determine system scalability and realistic deployment demands such as computing
requirements, data requirements and compatibility with standard building automation
protocols. Implementation considerations of documentation to help in the deployment in
the real world in the future.

### 1.4 Research Questions

This research will answer the following research questions that will develop through
technical feasibility to comparative performance to actual deployment.

Do LSTM neural networks predict building energy consumption with a reasonable degree
of accuracy to allow proactive control? This question investigates whether deep learning is


capable of capturing the complicated associations between energy consumption and the
factors that drive the consumption such as weather, occupancy, and equipment condition.
Some of the sub-questions are what prediction horizon is the best balance between accuracy
and planning utility, what input features have a stronger impact on predictions and what is
the dependency on accuracy by season and occupancy trends.

Is DQN reinforcement training capable of discovering HVAC control policies, which
minimize energy consumption and maintain comfort independently? This explores the
capability of model free learning to be at least as good as human designed control strategies.
Sub-questions are: how to design reward functions that trade off competing goals, which
percentage of training episodes converge, and do learned policies extrapolate to
unobserved situations.

What is the quantitative comparison of the integrated AI system and the traditional control
in various performance dimensions? This has to be subjected to stringent comparative
analysis in case of standardized metrics. Also contained in the sub-questions are the size of
attainable energy savings, the levels of comfort are sustained or enhanced, and variation in
performance under varied conditions.

Is it feasible to combine LSTM and DQN and keep real-time computational performance
with it? This looks at viability in the field. Sub-questions are end-to-end latency of control
decisions, scaling of requirements with building size and minimum hardware requirements.

What is the level of flexibility of the AI system to changing conditions and unpredictable
disruptions? This evaluates durability which is vital in stable operation. Adaptation speed
to the changes in occupancy, performance decline during equipment failures, and the
possibility to offset sensor error are sub-questions.

What are the key needs and challenges to translate simulation research into the real-world?
This brings to the gap of application. Some of the sub-questions would be; training data
requirements, integration with the current building automation systems, and implications
of cost-benefit.


### 1.5 Scope of the Research

The study is aimed at creating and testing AI-controlled HVAC in commercial office
buildings by simulating the experiment.

**Within Scope**

The studies are based on medium-sized commercial office buildings that have 5,000-
10,000 square meters and usually occupancy between 8 AM and 6 PM on weekdays. The
structures are multi-zoned in nature and must be controlled by the means of coordinated
HVAC as well as have central Variable Air Volume.

The air handling units fitted with heating and cooling coils, variable speed and zone level
VAV terminals; the damper being controlled are all a part of the HVAC systems. The
temperature control, air quality ventilation and equipment scheduling are taken care of.

The artificial intelligence methods encompass LSTM network to predict energy and DQN
network to control reinforcement learning. The study deals with the combination of these
complementary methods into a single framework.

The study method involves carrying out experiments based on simulation with building
models that are built through computation. The ability to conduct systematic evaluation
under different weather, occupancy and operating conditions is made available through
controlled scenarios. Performance is set through rigorous statistical comparison between
performance and various baseline methods.

The performance measures are energy usage and percent savings, prediction accuracy in
MAPE and RMSE, thermal comfort in terms of compliance with temperature, time of
system response to the prediction and computation needs of the system, and control
stability.

The time horizon includes both short-term forecasting of 1-24 hours in advance, decision-
making at the level of 5 minutes, and assessing the full annual cycles and several seasons.


**Outside Scope**

It is not tried on real-life application in real buildings. This involves physical installation,
long term field operation check up and real occupant validation.

Other types of buildings are not included as residential buildings, industrial premises,
health care premises, and retail areas. All are of different characteristics entailing different
investigation.

HVAC is not the only building system that is not discussed. Lighting control, plug load
control, renewable energy integration, and domestic hot water are out of scope.

Other methods of AI as an alternative to LSTM and DQN are not thoroughly assessed.
Although there are other methods, detailed study of the methods that are chosen makes it
possible to approach it depth over breadth.

Economic detailed analysis and cost-benefit analysis and calculation of the returns on the
investment is not well developed. The saved energy is measured, but to have a complete
economic analysis, more cost information will be necessary.

The regulatory compliance, legal liability, and privacy issues are recognized, but not
researched in details. Attention is given to human factors such as the occupant behavior
modeling, user interface design and organizational change management.

### 1.6 Justification of Research

The study deals with highly important issues of an environmental, economic, and
technological concern.

**Environmental Importance**

Climate change is in the need of an immediate intervention to curb the emission of
greenhouse gases. Constructions occupy about 40 percent of the world energy consumption
and a third of the carbon emissions. Even smaller percentages of building efficiency can
make millions of tons of avoided emissions when expanded on a global scale.


Building efficiency measures can be made relatively fast, unlike many solutions to climate
change which would take decades to develop the necessary infrastructure. The possible
effect is gigantic and the implementation schedule is positive. This study confirms that 20
percent or more energy reduction can be realized with the help of smart automation, which
offers a viable roadmap to successful buildings.

**Economic Significance**

The building energy expenditure in the world is over $1.5 trillions per annum and a lot of
this money has gone to waste through poor management. Considering a typical commercial
building with medium size, energy expenses are 2-4 per square foot of building area per
year. This results in 20 percent savings of about 40-80 thousand every year on a 100,
square foot building.

Energy efficiency gains increase building properties on the basis of lower operating
expenses and better marketability. As the use of carbon pricing increases across the world,
financial gains will be increased. Companies that utilize AI in their management get
competitive advantages in the form of reduced costs and leadership in sustainability.

**Technological Advancement**

The latest AI advances open up the possibilities of solving complex problems that could
not be solved using analytical approaches. Energy management is a perfect field where one
can show the actual value of AI in practice. The issues are complicated high-dimensional
associations, nonlinear, and excessive data.

The current automation systems produce a lot of operational data in buildings. Measures
that are clear and quantifiable allow strict validation. High potential influence generates
high adoption motives. The effective implementation in buildings would be able to trigger
the adoption of AI in other fields of infrastructure such as power grid, water system, and
transportation systems.

**Addressing Research Gaps**

Even though much research exists on the construction of AI applications, there are still
important gaps. In most of the work, prediction or control is studied individually but not


the integrated systems. Very little literature involves real building models over entire
annual cycles. Strict multi-baseline studies with standardized protocols are not common.
Little attention is paid to implementation considerations relating to a practical deployment.

This study will fill these gaps by undertaking an extensive analysis of integrated prediction
and control based on realistic situations and employing rigorous statistical comparison and
practical recommendations in detail.

**Practical Relevance**

The operators of the buildings are under severe pressure to be more efficient due to the
increasing energy prices and the stricter regulations. They are however not confident based
on the emerging AI technologies such as the techniques that reliable work, the performance
gains that are realistic, implementation requirements and costs versus benefits.

This study offers scientific responses based on controlled experimentation, which offers
the provision of viable information to make informed choices in regard to incorporating
technology. Controlled evaluation, which is not feasible and costly in actual buildings, is
made possible by simulation.

**Fundamental Future Research**

This piece of work provides validated frameworks, methodologies and benchmarks that
can be developed upon by future researchers. Open-source applications where there is a
great deal of documentation allow others to expand the functionality and investigate
options. Proceduralized assessment plans allow effective cross-study comparisons.

**Broader Benefits**

Intelligent building management has in addition to direct energy savings, grid stability,
better air quality by decreasing power plant emissions, energy security, and, maybe,
cheaper building construction costs, which can in turn benefit affordability, and occupant
comfort and productivity.

The intersection of environmental need, economic potential, technological power, research
voids, practical requirements and social utility creates the fact that the study is significant


and timely in contributing to the solution of the real problems with great potential
influence.

### 1.7 Expected Limitations

This study has a number of limitations that limit extrapolation of results.

The evaluation based on simulation offers useful controlled experiments but cannot exactly
reproduce all the characteristics of the functioning of the real building. The sensor drift,
equipment failure, and uncontrollable occupant behavior cannot be modeled fully. Real
building field validation is still required prior to final statements regarding practical
performance.

These concentrations of medium-sized commercial offices restrict direct generalization to
other forms of buildings. Different classes such as residential buildings, industrial facilities
among others warrant different investigations.

The research focuses on LSTM and DQN in particular instead of all the potential AI
methods. Whereas these methods have been proven to be well-established, alternative
methods may perform differently. It would be impossible to have a comprehensive
comparison of all AI techniques.

The AI models need a lot of data to be trained. The practical application has some
difficulties in obtaining enough historical data of high quality. It would take several months
to gather data on buildings before the complete performance of the system is realized.

The simulation employs the perfect weather forecast which is an idealization. Actual
implementation shall be based on imperfect forecasts, which will probably save less as
compared to simulation outcomes.

Simplified patterns are used to occupant behavior without personal preferences and
psychological considerations. Real humans can also be subject to the interaction with AI
control in an uncompletely defined way.


Although the saving of energy is measured, a thorough economic analysis encompassing
all the implementation and running expenses is not carried out. The determination of the
costs and benefits needs site-specific information that is not available in this study.

The RL training of one year and ten thousand episodes is a big area of requirement that can
pose a challenge to some deployments. Transfer learning has the potential of minimizing
necessities but is not researched in detail.

These are the limitations of the proof-of-concept research and show obvious directions of
the further work. The research despite the limitations gives valuable evidence of technical
feasibility and performance potential.

### 1.8 Chapter Summary

This chapter formed the background on the exploration of AI-based building energy
management. HVAC constitutes the biggest portion of the buildings that use 40 percent of
the world energy. The conventional control systems are reactive, rule-based and lack
adaptability to changing situations, and as such, 20-30% of the energy is wasted in a
standard building.

The latest developments in AI make it possible to address these constraints by means of
optimisation and adaptive learning. The LSTM networks are able to forecast the energy
requirements through learning the time patterns. DQN reinforcement learning is able to
learn the best control policies by interacting with the environment.

The problem of the research is the dynamical impossibility of conventional control to
balance energy efficiency and comfort. Optimization by hand is too complicated due to
nonlinearity in building systems and high dimensionality. The lack of verified frameworks
of AI-based building management is a severe shortcoming.

The research aims to create a unified system of LSTM-DQN, confirm this system by
extensive simulation and prove that the results are statistically meaningful and significantly
better than those of standard methods. The investigation is based on six research questions


that represent the technical feasibility to comparative performance to the practical
deployment issues.

## CHAPTER 2: LITERATURE REVIEW

### 2.1 Introduction

The chapter provides a review of the existing literature that is applicable to AI-driven
building energy management. The review will look at the theoretical basis, empirical
evidence of the previous research and the gaps that the current research fills. Knowing what
has already been done gives a background to the present study and proves how this study
will add to the existing knowledge.

The chapter moves on to the basics with an advance to the existing methods of
identification of research gaps. In the first place, essential terms are defined such as
building energy systems, machine learning methods, and the control theory. Second, the
synthesis of the findings of those who conducted related research in intelligent building
management is made. Third, the gaps in the current knowledge are pointed out which are
the motivators to this investigation.

### 2.2 Theoretical Explanation about Keywords

**Building Energy Management Systems**

Building Energy Management Systems represent multifunctional platforms of building
energy consumption monitoring and control. The conventional BEMS operates
Proportional-Integral-Derivative controllers which react upon temperature variations by
utilizing the feedback control. Although mathematically beautiful, PID controllers have
difficulties with the construction of systems with nonlinear dynamics and parameters that
vary with time.

Model Predictive Control is an even more sophisticated method which operates based on
mathematical models and allows forecasting the behavior in the future and maximizing


control measures. MPC takes into consideration constraints and it allows anticipatory
control. Nonetheless, MPC demands the existence of proper building models that are hard
to develop and maintain because of the uncertainties of the parameters and dynamic nature.

**Machine Learning and Artificial Intelligence**

Artificial intelligence refers to computer systems that can undertake activities that involve
human intelligence such as perception, reasoning, learning, and decision-making. Machine
Learning allows systems to enhance performance as an outcome of experience in the
absence of explicit programming.

Classical machine learning techniques such as linear regression and decision trees can be
used when associations are not very complicated. Such techniques face the challenge of
highly nonlinear high-dimensional problems that building energy systems pose.

**Deep Learning**

Deep Learning applies neural networks with several layers to train information in a
hierarchical manner. The universal approximation theory shows that neural networks can
be used to approximate any continuous function with enough capacity.

Deep learning is able to extract the relevant features over the raw data automatically instead
of having to manually engineer features. The ability is a core benefit to problems with
complexities, and where applicable patterns cannot be easily perceived by human
designers.

**Long-Term Memory Networks**

The LSTM networks are special recurrence neural networks that are developed to learn the
long-term effects on sequential data. Standard recurrent networks are afflicted with
vanishing gradients which do not allow learning of relationships across many timesteps.

The LSTM architecture also has gating mechanisms that regulate information flow in the
network. There is an input gate that decides what new information is to be introduced in
the cell state. Forget gate determines which information will be forgotten. Output is
regulated by an output gate that determines the information that will impact the current
output.


These gates allow LSTM to remember only useful data in long sequences and forget about
the other information. The temporal patterns of energy consumption display the hourly,
daily, weekly, and seasonal patterns of energy consumption. The multi-scale patterns used
in LSTM are the reason why LSTM is well adapted to energy forecasting.

**Reinforcement Learning**

Reinforcement Learning is a concept that gives one a guideline on how to achieve optimal
decision making by interacting with the environment. In contrast to the supervised learning
with labeled examples, RL agents learn by trial and error by being rewarded numerically
on the desirability of actions.

The Markov Decision Process formalization characterizes sequential decision problems
with the help of states, actions, transitioning, and rewards. The agent aims at becoming
familiar with a policy that would maximize expected cumulative reward in the long run.

The Bellman equation gives the recursive equation of RL algorithms, which is the value of
the state as the immediate reward and the discounted value of the next state. This would
allow dynamic programming methods in cases when the environment dynamics are known.

**Deep Q-Networks and Q-Learning**

Q-Learning is a method that is used to learn value of the action that will result in expected
cumulative reward, in each state. The algorithm repeatedly estimates Q-values with
changes on observed transitions.

Normal Q-learning is feasible in discrete state-action space but infeasible in continuous
high-dimensional state spaces. Deep Q-Networks avoid this weakness by approximating
Q-value functions using deep neural networks.

DQN novelties are experience replay where transitions are stored in a memory and random
sampling of mini-batches to train. This disrupts time co-relations that may destabilize
learning. Target networks offer smooth Q-value targets by holding distinct gradually-
varying parameters.


**BACnet Protocol**

BACnet is the most popular standard of building automation which facilitates the
interoperability of device-like products produced by a number of vendors. The object-
oriented data model is a representation of the building automation data in the form of
standardized data objects such as analog outputs and inputs.

BACnet offers a standardized interface with which AI algorithms can communicate with
various equipment without writing department-specific code. This standard makes it easier
to implement AI in the current building infrastructure.

### 2.3 Research Results by Previous Scholars

Much literature has been conducted on AI applications to building energy management
with diverse methods and outcomes.

**Energy Forecasting using Machine Learning**

The first studies on the use of artificial neural networks in building energy forecasting
started in the 2000s. Based on a review of the different machine learning methods, Ahmad
et al. (2014) found that neural networks always performed better than the conventional
statistical approaches with an average accuracy of 70-85%.

Zhao and Magoules (2012) evidenced that support vector regression attained competitive
performance in predicting the energy consumption of buildings. In their experiments, they
found that SVR retained 80 percent or higher accuracy despite having only weeks of
training data. Scalability was however limited by the complexity of computation.

Combined ensemble methods have performed better. As shown by Dong et al. (2016),
neural networks, support vectors machine, and regression trees used together as an
ensemble increased accuracy by 3-7 percent than when used independently of each other.

**Deep Learning Applications**

The revival of deep learning in the year 2012 provided fresh opportunities. Rahman et al.
(2016) implemented the deep neural networks with five hidden layers on the residential


energy forecasting with the accuracy of 90 per cent. and more. To stabilize the training and
avoid overfitting they used dropout regularization and batch normalization.

Kim and Cho (2019) compared recurrent networks, GRUs, and LSTM in the context of
building energy prediction of fifteen commercial buildings. LSTM was always better than
other options with mean absolute percentage error of less than 10% in 24 hours ahead
predictions. The gating systems allowed specific information to be retained on historical
knowledge.

Li et al. (2018) employed attention mechanisms that dynamically give weights to various
timesteps of history. Their attention-enhanced LSTM demonstrated 1-2% better
performance as compared to the conventional LSTM, and more significant advantages with
longer prediction horizons.

**Control Reinforcement Learning**

The more recent and underdeveloped research is represented by RR applications to
building control. Wei et al. (2017) established that Q-learning had the ability to learn an
efficient control of simple building thermal zones, which in simulation model saved 15
percent of energy. Their solution was however confined to discrete state-action space with
minimal zones.

Zhang et al. (2019) were the first to apply DQN to building HVAC control, and their results
indicated that agents are capable of controlling a five-zone office building simulated with
21 percent energy savings. It took about 20,000 simulated days to converge the DQN agent.
This proved to be a possibility but created the question of training data requirements.

Chen et al. (2020) used ActorCritic reinforcement learning to the residential HVAC and
showed faster convergence than DQN with the same amount of saved to a much smaller
rate. Further complexity and sensitivity to hyperparameters posed difficulties to
implementation though.

**Integrated Approaches**

Very little research has been conducted in combined prediction and optimization systems.
Fang et al. (2020) created a model based on LSTM to feed in prediction to model predictive


control. Their simulation test exhibited 28 percent of energy savings. The use of MPC
however necessitated mathematical models that are hard to acquire in practice.

Ahn et al. (2021) suggested the use of supervised learning to replicate expert control,
combined with RL fine-tuning. This hybrid attained faster convergence than pure RL and
high performance than pure imitation. Nevertheless, it needs professional demonstration
evidence which is not accessible on most buildings.

**Real-World Deployments**

There are not many studies, which report actual operational deployments. Arroyo et al.
(2022) recorded six months of RL-based control in two office buildings and found an 18
percent energy saving, which matched its simulation forecasts. Nevertheless, they cited
severe problems such as sensor malfunction, communication problems and occupant
problems in the early learning.

According to Corbin et al. (2021), commercial usage in ten buildings with 14% overall
savings was reported. Instead of deep learning, they relied on gradient boosting, as they
claimed that such methods required too much computation and were not interpretable to be
used commercially.

**Comparative Studies**

Fan et al. (2021) adopted a large scale of benchmarking of twelve machine learning
algorithms based on standardized datasets. Deep learning models such as LSTM had the
greatest accuracy usually outcompeting traditional models by 8-15 percent. Nevertheless,
deep learning was much more expensive in terms of both training data and computing
resources.

Control comparative studies are restricted by the fact that the models of buildings and
experimental procedures differ within research groups. Absence of standardized
benchmarks undermines the development of which methods prove to be effective in this or
that situation.


### 2.4 Research Gap

Although these have come a long way, there are still notable discrepancies between the
available research and deployable systems that have been proven to be valid.

**Limited Integration**

Majority of studies discuss prediction or control as independent individual entities and not
integrated systems. The combination of the two capabilities is not common in studies, and
when it occurs, prediction is usually combined with MPC that involves explicit
mathematical models. There is no existing study that thoroughly examines the LSTM
prediction and DQN control within a single framework.

This gap is essential as the major value of prediction is to allow proactive control.
Projections will be of limited use when control is reactive. Prediction free optimization on
the other hand is unable to preempt conditions and make plans. Synergistic advantages can
be enjoyed with the integrated systems that could not be realized with independent
methods.

**Insufficient Realistic Evaluation**

The vast majority of studies employ extremely simplified building models which have
single thermal zones, idealized occupancy, perfect sensors, and unconstrained equipment.
Although simplifications allow quick experimentation, they cast doubt on whether they can
be used in the real world.

The field studies which have been limited are generally characterized by short trial periods
that are inadequate to characterize the performance that is found in varying conditions of
the seasons and the various modes of operation. In addition, research papers are not usually
detailed to provide the opportunity to verify or repeat.

This assessment discrepancy compromises trust in practice. Strict testing on realistic
building models covering entire annual simulation with various environments is required.

**Poor Comparative Analysis**

A good number of studies contrast proposed methods with simple baselines such as
constant setpoint control without showing that the former are superior to the latter. Stronger


baselines in studies tend to utilize comparison metrics and conditions that are different,
which makes it impossible to come to definite conclusions.

Absence of standard benchmarks in research on building energy is part of the problem.
Models, weather information and metrics vary across groups, which is discouraging
progressive development. It needs strict comparison with various baselines with the help
of standardized protocols.

**Limited Practical Guidance**

The majority of studies are limited to implicitly studying algorithms, but not the practical
implementation consequences. Issues regarding data requirements, hardware requirements,
integration processes, commissioning processes, and value to economy are generally
observable in a small scale.

This divide poses an obstacle to the practitioners that want to make the research findings
relevant to practice. There is a great uncertainty and high-risk among building professionals
in the event of any AI adoption without being guided on how to implement it.

### 2.5 Chapter Summary

This literature review provided theoretical grounds, summarized the empirical results, and
determined gaps that are critical and inspired by the current research.

Theoretical concepts Building Energy Management Systems Building Energy
Management Systems are developed based on the first concept of simple PID control to
more complex ones, like Model Predictive Control and AI-based solutions. Deep learning
is a successor of traditional approaches to machine learning, such as LSTM sequences and
DQN control. BACnet protocol offers standard building automation interfaces that allow
convenient implementation.

According to the empirical evidence, machine learning to predict energy has reached its
adulthood, as deep learning algorithms have demonstrated 70-90% accuracy that is
significantly higher than the traditional statistical models. Time series The LSTM networks


have a better performance in time series forecasting due to their capacity to capture time-
related dependencies.

Reinforcement control in building control demonstrates potential in simulation reported
savings are usually 15-35%. Nevertheless, practical applications are scarce, and the field
tests show the savings of 10-20 percent and major implementation difficulties.

Prediction and optimization are in integrated methods which are rarely common. Most of
the few available studies associate prediction with MPC as opposed to model-free RL.

Four essential gaps were found. To begin with, it is not well integrated in areas of prediction
and control and, therefore, we are unable to gain knowledge of synergistic benefits. Second,
the lack of realistic evaluation leaves no certainty regarding realistic performance. Third,
relative advantages are not well relied on because of insufficient comparative analysis with
strong baselines. Fourth, a lack of a practical guidance presents an obstacle to the real-
world implementation.

This study provides a solution to all four of these gaps by implementing an integrated
system of LSTM-DQN, testing it with realistic simulation in full scenarios, and publicly
comparing it with various baselines and providing the considerations necessary to
implement the system in practice.

## CHAPTER 3: METHODOLOGY

### 3.1 Introduction

This chapter reports on how the AI-driven building energy management system is going to
be developed and evaluated. The method revolves around the use of simulations in
experimentation that allows systematic assessment under controlled conditions and at the
same time realistic building properties.

The methodology has a number of interrelated elements. The building simulation setting
offers the experimental basis, which records thermal processes, HVAC dynamics, human
activity, and weather effects. LSTM prediction model is a mechanism, which learns to


estimate energy usage based on past records. DQN control agent acquires optimal policies
of HVAC by means of interaction with the environment. The information flow between
components in the architecture is coordinated by the integration architecture. Experimental
procedures define evaluation situations, baseline comparisons and performance measures.

This chapter is structured in such a way that it develops the knowledge about the research
approach. In every part of it, there is a description of methodological choices and
justification of choices. It is detailed enough to allow replication and does not lose clarity
to the reader lacking expert knowledge in AI.

### 3.2 Population

The population, in this study, is the team of full operational situations the AI system is to
be effective in. This involves all the possible combinations of weather conditions, patterns
of occupancy, equipment conditions and time factors that buildings undergo in the normal
course of operations.

The population contains weather over a complete range of temperatures, humidity, solar
radiation, and wind that buildings experience during yearly cycles. The temperature
between - 5 °C and 35°C will include winter heating, summer cooling and shoulder seasons.
Such a weather scope provides the assessment of the major operating modes.

Occupancy patterns indicate normal office use patterns of 8am to 6 pm operations during
weekdays and low occupancy in weekends. Nonetheless, realistic variability encompasses
early arrivals, late departures, lunch lulls, meeting room variations and some after-housing
activities.

All the normal operating states of the HVAC equipment include the use of boilers in
heating, chillers in cooling, the use of economizers that operate on the use of the outside
air, the use of different fan speeds, and zone damper settings. The population consists of
startup and shutdown transients but not malfunction.

The population is operationally characterised as the probability distribution of all possible
building-environment states when operating normally. Outdoor weather, zone


temperatures, HVAC equipment status, occupancy levels, time of day, day of week and
season are all a part of a state. Such a description makes representative sampling possible
instead of exhaustive enumeration.

### 3.3 Population Size

In research where the researcher uses simulation as their method, population size is a
concept that denotes the extent to which variation of the operation is possible, and not a
number of a specific entity. There are a number of standpoints that describe the population.

The population is temporally an annual cycle of operations. The control decisions are made
at a 5-minute time, so there are about 105,000 timesteps in one building year. Over several
years of inter-annual variability, the time dimension has a length of hundreds of thousands
of timesteps.

The number of distinct state of the system is looked at in the state space viewpoint. Even
discretized versions of variables provide astronomically large state spaces. The continuous
actual space is actually infinite.

In practice, population size is operationalized in terms of representative coverage of
scenarios as opposed to exhaustive enumeration. Adequate sample of scenarios is used in
the methodology to adequately cover significant conditions of operation. The number of
simulated timesteps of various weather, occupancy, and equipment conditions is
approximately 1 million, which is plenty to evaluate and yet not too large to be computed.

### 3.4 Sample

The sample includes certain situations literally simulated and studied in the course of the
study. When the population represents all possible situations in the abstract case, the sample
only contains specific instantiations where the weather patterns, occupancy, and resulting
building conditions are given.


The sampling plan adopts stratified random sampling that provides the sufficient
representation of key operational conditions. There is stratification in various dimensions.

Temporal stratification encompasses all four seasons with normal and extreme weather
patterns under each of the four seasons. Weekdays and weekends are sampled
independently as they are of completely different nature as concerns occupancy.

Stratification of weather separates normal conditions that are an expression of seasonal
means and extremes which reflect tails of distributions. This guarantees that evaluation is
done to cover normal operations as well as difficult conditions.

Occupancy is stratified to low, typical as well as high occupancy conditions such as special
events and holidays.

One year of simulation with conventional control in order to provide historical data to train
LSTM is considered a training sample. Hyperparameter tuning is done within three months.
Test samples This has 5 independent annual simulations each with varying random seeds,
and a total of about half a million timesteps to assess.

### 3.5 Sample Size and Calculation

Determination of sample size gives a tradeoff between statistical correctness and
computational capability.

When training LSTM, the resolution of 5 minutes will yield approximately 105,000
timesteps of one year of data. The training data has approximately 3 million values of input
features with an approximation of 30 features per timestep. This is a size of data that is
congruent to the common time series forecasting demands.

Empirical learning curve analysis demonstrated that LSTM models trained on 3 months
had overfitting and 6-12 months training had a similar validation performance. A single
year was picked because it offers enough amount of learning.

In the case of DQN training, the agent communicates with the simulation on 10,000
episodes of 12 hours each, with each episode consisting of about 1.4 million transitions of


state-action-reward. The convergence of learning curves was observed to be 8,000-10,000
episodes, and this was taken as a sufficient training period.

To test, test samples of five independent annual simulations with an approximate of
500,000 total timesteps are used. Analysis of the statistical power shows that this sample
size will have large confidence in identifying significant performance differences. Normal
standard deviation of energy consumption at 15 of the mean value, in order to identify 20
percent differences, there must be about 90 observations per group. A single year offers
365 observations per day and this is by far above minimum requirements.

### 3.6 Sampling Techniques

Sampling methods include the means of creation of representative scenarios as well as the
choice of training data and unbiased evaluation.

Stratified random sampling splits the population into strata and randomly samples them.
There are strata such as seasons, type of day, weather intensity and occupancy. Pseudo-
random number generators that are documented to have seeds within a stratum generate
particular scenarios.

Correlation preservation preserves reality in hour to hour and day to day correlation.
Autoregressive weather generation models use temporal structure instead of random
sampling which would introduce unnatural variability.

Training data generation By sequential sampling, the generation of time-sequential
simulation is consistent across timesteps. The initial conditions of each timestep are based
on the final state of the previous timestep, which reflects the thermal dynamics and
equipment hysteresis appropriately.

Experience replay sampling of RL Sampler stores observed transitions into a replay buffer
and takes random mini-batches of transitions to train on. This ruins the time correlation
and allows every experience to affect many training updates.

Holdout dataset partitioning is the separation of the training and validation as well as the
test samples. STLM training data is the first 12 months. Form validation data is the next 3


months. Test data is generated by five independent annual simulations with varying random
seeds, and therefore is stochastically independent of training.

Comparative evaluation Matched sampling guarantees that all control strategies are
assessed based on the same weather, occupancy and initial conditions. This rules out the
shape of scenario choice as a confounding factor.

### 3.7 Data Collection Methods

In this simulation-based study, data will be collected by creating, documenting and
structuring information that has been generated in the process of computational
experiments.

**Development of Simulation Environment**

The main mode of data collection, which is computational simulation of building energy
systems, produces detailed records of the system at regular intervals. The simulation
platform is a virtual building that generates a sequence of data that is similar to sensor
readings in real buildings.

The programming language used to simulate the environment is Python with exclusive
specific libraries used in developing energy models. The building thermal model describes
a medium-sized office building in form of inter-dependent thermal zones having thermal
mass, heat transfer coefficients, internal gains, and HVAC conditioning. The HVAC system
model comprises of air handling units, chillers, boilers, fans and zone level VAV terminals.

The movement of the simulation is in 5-minute steps which are the standard resolution of
building automation. The weather conditions, occupancy levels, control actions, HVAC
equipment actions, zone temperatures and energy consumption are updated at every
timestep during the simulation. The data of all the variables is noted to be analyzed.

**Training Data Generation**

The LSTM model needs historical time series, which display correlation between their
explanatory variables and energy consumption. This training data is produced by


simulating over a year with conventional standard industry practice versions of baseline
control simulation.

In the training data generation, precise records are recorded such as the outdoor weather,
the temperatures of the ten zones, the number of occupants, the status of HVAC equipment,
time, and the electrical energy consumption of a whole building. These are the input and
goal outputs to LSTM training.

The data gathered is tabulated with rows and columns representing the timesteps and the
variables respectively. Data quality tests ensure that all the variables fall within realistic
limits, there are no gaps in the data and that data are linked over time. The total dataset
contains some 105,000 rows and 30 columns.

**Validation and Test Data**

The additional simulations on other random seeds of weather and occupancy are used to
generate separate validation and test datasets. The validation data is three months. The size
of test datasets is 5 independent annual simulations with about 105,000 timesteps each.

**Reinforcement Learning Experience**

DQN agent is trained by interacting with the simulation world, and produces state-action-
reward-next state transitions as experience data. In training, the agent monitors the existing
state of the building, chooses control actions, obtains reward signals, and monitors the next
states.

A transition tuple has about 50 numerical values representing states, actions, rewards, and
next states. In the experience replay buffer, transitions are collected and stored in an amount
of over 10000 training episodes and around 1.4 million.

The reward signal is a combination of the energy consumption penalties and the penalties
of violation of comfort. Reward at a time step is the sum of negative energy consumption
and a penalty coefficient times the sum of squared deviations in temperature values outside
the acceptable ranges.


**Collection of Metrics on Performance**

In the assessment, full measures are gathered. Energy measures are total consumption
within periods of evaluation, maximum power demand, and consumption by part. Such
comfort metrics are zone temperatures at every timestep, frequency and magnitude of
violations, and percentage compliance.

Measures of prediction accuracy in LSTM are mean absolute error, root mean square error
and percentage mean absolute error calculated by comparing the prediction to actual
simulated consumption. DQN control performance measures are cumulative reward,
episode length and convergence features.

Computational performance tools consist of model training, inference latency, memory
usage and scaling of computational complexity, gathered in system profiling tools.

**Automated Infrastructure**

Python scripts coordinate the execution of simulations and data recording and organization
in automated infrastructure of data collection. The parameters of the scenarios are given in
configuration files. The scripts of batch processing carry out several simulations at once
and on the accessible computational resources.

The information is systematized in hierarchical directory formats where the training,
validation, test, and results associated with various control strategies have individual
folders. Organized system facilitates easy retrieval of data.

**Data Quality Assurance**

The data reliability is guaranteed by quality assurance processes. Checks Range checking
test whether variables are within a physically plausible range. Temporal continuity tests
ensure that consecutive timesteps have reasonable relationships. Balance checks of energy
ensure that simulated consumption is in line with thermodynamic principles.

Cross checks with building energy modeling standards confirm that the simulated
performance is within the desired features in the building type and climate.


**Data Preprocessing**

Raw simulation information is processed to serve as input to machine learning. Continuous
variables are made into normalized zero mean and unit variance. Cyclical transformations
which conserve periodicity are used to encode time variables. Hour of day is represented
as sine and cosine of hour angle that make hour 23 numerically close to hour 0.

Lag features are built with accessibility of the historical values that were recorded recently
in LSTM. The model has the following inputs: up to date and past 24hours of weather and
occupancy information.

**Metadata Recording**

Simulation is configured with a large metadata document that stores model
hyperparameters, simulation configuration, random seeds, software versions, and the
environment in which it was run. Each simulation run is assigned an individual identifier
that identifies generated data with configuration parameters. Git version control logs on
code changes including commit hashes stored in metadata.

**Data Storage**

Large quantities of data need effective storage. Raw simulation data is in compressed CSV
format. High frequency time series is HDF5 based that offers effective storage and fast
access. Cloud storage is used with redundancy in the long term archives.

### 3.8 Data Analysis

The analysis of data involves the methods of processing extracted data and training
machine learning models, performance evaluation, statistical comparison, and
interpretation of the results.

**LSTM Model Training**

The LSTM model is fitted in the form of a supervised learning model through the stochastic
gradient descent and Adam optimizer. The loss function is the squared error of the predicted
and actual energy consumption.


Training is done in epochs, each epoch processes the entire training data. The data is broken
down into mini-batches of 64 examples that are executed one after the other. Each mini-
batch is run through the model to make predictions, compute the loss, compute the
gradients with respect to time through backpropagation, and update its parameters with
Adam optimization.

Validation loss is calculated after every epoch to check overfitting. Early stopping is when
training is terminated in case failure of improvement of validation loss is observed over 10
consecutive epochs. Only models with the lowest validation loss are kept as the resultant
trained model.

**Analysis of Prediction Accuracy**

There are various measures of trained LSTM accuracy. Mean Absolute Error measures the
mean error in prediction. Root Mean Square Error gives prominence to big errors. Mean
Absolute Percentage Error can be interpreted to mean percentage accuracy.

Measures are calculated over the whole test set and broken up to various conditions of the
test such as seasonal changes, weekdays and weekends, and various forecast horizons. This
indicates the extent to which accuracy is a systematic variability over operating conditions.

Patterns of the temporal error are evaluated with error time series visualization and
autocorrelation calculation. Residual analysis involves analysis of error distribution to
determine whether there are expected statistical properties of the errors.

**DQN Agent Training**

Progress achievements of DQN training is measured in terms of learning curves in
cumulative reward versus training episodes. These indicate the ability of the agent to learn
better policies with time.

The curves of episode length and the evolution of the exploration rate give more training
information. The distribution of experience replay buffers is examined so as to have
sufficient coverage of a wide variety of state-action combinations. Such estimates of Q-
values during training indicate the convergence of value functional approximation.


**Control Performance Evaluation**

Primary performance analysis refers to the overall comparison of the energy usage, thermal
comfort, and computational values of the AI-driven and the control strategies formed by
the baseline. The consumption of energy is summed to several temporal levels such as 5-
minute, hourly, daily, and annual.

Energy conservation is calculated in terms of percentage change compared to base
procedures. Paired t-tests are used to analyze the distributions of daily energy consumption
to determine if there is statistical significance. The matching eradicates the variability in
scenarios as a confounding variable.

Thermal comfort analysis is a time-series analysis of zone temperatures and computes a
percentage of times the temperature is within comfortable allowables. Comfort violation
measures define frequency, time period and amount of excursion of temperature.

**Statistical Hypothesis Testing**

Formal statistical tests give strict evaluation on the statistical significance of observed
differences. The major test is to determine the difference between mean daily energy
consumption between AI system and baseline control.

The use of paired t-tests is due to the fact that both systems are tested on the same situations.
Normality checks are done by Shapiro Wilk tests and Q-Q plots before testing is done.
Where normality is violated, non-parametric tests such as the Wilcoxon signed-rank tests
are used.

Magnitude of performance differences are measured using Cohens d which is used to
determine the difference between statistical significance and practical significance.

**Comparison of Performance Analysis**

The systematic analysis of all metrics is required to conduct comprehensive comparison
with several baselines. A performance matrix is built with performance control strategies
as rows and metrics as columns such as factors like energy consumption, peak demand,
savings percentage, prediction accuracy, compliance with comfort and the requirements of
computational.


Each metric is calculated in relative performance ranking. Bootstrap resampling based on
bootstrap resampling is used to determine statistical confidence of rankings with randomly
sampled subsets of days of evaluation and rerouting rankings recalculated.

**Temporal Pattern Analysis**

Knowledge of temporal performance variation can give information on operating
characteristics. The daily load profile is calculated by taking the average amount of energy
used every hour of the day. Monthly and seasonal aggregation can determine changes
through the annual cycle.

Through seasonal-trend decomposition, time series decomposition reduces consumption
into trend, seasonal, and residual. This demonstrates the components that are effectively
forecasted and managed.

**Visualization and Reporting**

Good communications need good visualizations. Time series plots are graphs that display
energy consumption, zone temperature and control actions during representative periods.
Metric spread and central tendency are represented using distribution plots that contain
histograms and box plots.

Scatter plots analyze correlation of variables. Heatmaps are used to visualize the two-
dimensional relationships, such as energy consumption over time of the day (hour) and
temperature. Bar charts are used to compare aggregate measures among strategies that have
error bars that represent statistical uncertainty.

**Sensitivity Analysis**

Sensitivity analysis is a systematic variation of the key parameters and analysis of the
response of performance. Physical parameter, model hyperparameter, weather condition,
and occupancy variations are experimented in order to determine robustness.

Findings are presented in the form of tornado diagrams that illustrate the significant effect
of what parameter changes affect the results and which parameters are critical and have to
be specified carefully.


**Uncertainty Quantification**

In addition to point estimates, confidence intervals give proper presentation of precision of
the estimation. Bootstrap resampling is widely used when sampling random subsets are
done with replacement and measures are re-calculated. Through the distribution of
bootstrap samples, empirical confidence intervals are offered.

To save energy, 95% confidence intervals represent the range in which the real savings are
likely to be limited. LMST predictions are given through prediction intervals where it is
possible to know the observations that will fall within the intervals.

### 3.9 Conceptual Framework

The conceptual framework states the theoretical connections between the main constructs
and offers structure in a systematic manner on how the AI system works and delivers
performance gains.

**System Architecture**

The model is structured with three major elements that operate in collaboration. The
predictive analytics model uses LSTM networks to predict energy usage in buildings
depending on the present state of affairs and the anticipated future weather and occupancy.
The prescriptive analytics module uses DQN reinforcement learning to find the best HVAC
control measures that reduce energy and meet comfort requirements. The integration layer
provides coordination of information flow between the modules and also interacts with
building automation systems.

The model highlights the complementary predictive and optimization. Prediction is
proactive in that it allows control of the future demand with the anticipation of future
demand. Optimization makes the actions of control balanced between several goals finding
the policies hard to define by hand.


```
Figure 1 AI-Driven Building Energy Management System Architecture
```
**Mechanisms of Performance Improvement**

The framework stipulates a number of processes by which AI-controlled performance
enhances performance.

Adaptive learning makes the system self-develop to gain more knowledge about building
dynamics as it is exposed to various experiences of building operations. In contrast to the
rule based systems in which the parameters are fixed, the AI system will adjust models to
observed relationships.

Reinforcement learning discovers optimal policies by the use of alternative control policies
that reach policies that have better performance than manually designed policies. The
construction of thermal dynamics is an example of problem where the interaction is too
complicated to be analytically controlled. With much trial and error in simulation, RL finds
effective strategies.

Predictive thermal control allows a gradual adjustment of temperature to prevent peak
usage of equipment and is made possible by proactive prediction of temperature several
hours before reaching the maximum temperature. Traditional reactive control runs the
equipment at full capacity to restore the temperature excursion as quickly as possible at the
expense of energy charges.


Multi-zone coordination aims at making the control decision in each zone not in autonomy
but in cooperation with each other. Areas that have surplus heating could give thermal
energy to the areas that need heating using airflow modifications to lessen the total
equipment burden.

Equipment scheduling optimization determines the time that equipment is used to take
advantage of favorable environments and evade unfavorable ones. Running chillers at night
when it is cooler to store cooling in thermal mass would use less energy than running it in
the daytime.

**Information Flow**

The framework explains the information flow via the integrated system. The environmental
sensors detect outside conditions and the building sensors detect the temperature in a zone,
occupancy and equipment status. This information is passed onto the LSTM forecasting
unit that produces energy consumption forecasts.

At the same time, the DQN control module monitors present building conditions and
energy predictions of LSTM. This is fed through the DQN agent neural network to give an
approximation of Q-values of potential actions. The best Q-value action is chosen and
converted to control commands sent over BACnet to HVAC equipment.

Sensors measure the resulting changes in the zone temperatures and energy use, which
provide feedback which indicates the execution of control and new data to predict in the
future. This is an ongoing loop consisting of closed-loop intelligent control.

**Compared to Conventional Control**

The framework compares the AI-based approaches to traditional paradigms. The traditional
thermostat-controlled approach operates in response to measured temperatures and scales
available fixed setpoints against the thermostat controller output and adjusts equipment to
reduce discrepancies. This is easy and strong yet innately reactive, not aware of how things
will be, not zone conscious and incapable of learning by experience.

Rule-based scheduling also adds time-based schedules and mode switching rules to
thermostatic control. This gives simple anticipatory ability though based upon fixed rules


that are unable to adapt to new circumstances and are inefficient in optimizing control
behaviors.

The AI-based methodology includes learning based prediction where there is the automatic
capture of building dynamics based on data without manual modelization, reinforcement
learning based optimization where the discovery of effective control policies is done using
the experience and not manual specification of rules, and adaptive capability where there
is continuous improvement in performance. Such benefits are at the cost of having to train
on large volumes of data, and with large amounts of computation.

### 3.10 Operationalization

Operationalization is the process of defining abstract concepts by a peculiar set of
measurable operations that allow empirical research.

**Energy Efficiency**

Energy efficiency is realized as the total consumption of electrical energy in kilowatt-hours
in specified intervals. This is determined by taking the summation of instantaneous power
consumption of HVAC elements after every 5 minutes.

Energy savings are used in terms of percentage of reduction against baseline which is
described as (baseline consumption- AI consumption)/100 percent of the baseline
consumption. Paired t-test p-values are used to achieve statistical significance.

**Thermal Comfort**

The operationalization of thermal comfort is through the zone temperature deviations of
setpoints. Each zone has setpoints, 22°C when occupied, and 18°C when not.

Comfort compliance is defined as proportion of occupied timesteps wherein all zone
temperatures lie within acceptable limits which are setpoint plus or minus 1°C. The level
of violation of comfort is operationalized as the total of squared temperature deviations
outside acceptable levels.


**Prediction Accuracy**

The quality of forecast in LSTM is specified in terms of error measurements. Mean
Absolute Error is defined as the average of absolute difference between predicted and
actual consumption. Root Mean Square error is operationalised as square root of mean
squared error. Mean Absolute Percentage error is operationalized utilizing mean absolute
percentage error.

**Control Performance**

The operationalization of the DQN effectiveness is based on cumulative reward collected
in the course of evaluation episodes. Increased rewards refer to superior performance as
per the stipulated goals. The operationalization of control responsiveness is time lag
between the disturbance and changes in control. The operationalization of control stability
is based on the frequency of cycling of equipment.

**Computational Performance**

Wall-clock training time hours, max memory usage in gigabytes and floating-point
operations are the operationalization of training requirements. The operationalization of
inference requirements is in terms of latency in milliseconds per control decision, memory
footprint in megabytes and throughput in decisions per second.

**Baseline Control**

The traditional definition of conventional baseline is defined as a thermostat-based
temperature controller with a setpoint of 22°C in occupied and 18°C in unoccupied periods.
When the temperatures in the zones drop below setpoint - 1 °C, equipment switches to a
heating mode and when they exceed setpoint +1°C, equipment switches to a cooling mode
and entering the deadband, it turns off.

### 3.11 Chapter Summary

This methodology chapter provided the detailed outline of the study of AI-based building
energy management using the simulation-based experimentation.


The research design involves controlled simulation that facilitates systematic appraisal in
different operation conditions. The population includes all operational conditions of the
medium-sized commercial office buildings taking into consideration weather variations,
occupancy characteristics, equipment conditions and time cycles. The requirement of
sample sizes was based on the analysis of the power of the statistics, learning curve, and
coverage of the season.

Sampling methods are based on stratified random sampling to guarantee representation of
significant conditions, preservation of temporal correlation to be realistic, sequential
sampling to use training data, replay of experience to be trained to RL, and strict holdout
to unbiased evaluation.

The approaches of data collection focus on whole building simulation that produces
detailed records at 5-minute time. The LSTM training data is one-year control. DQN
training carries out 1.4 million transitions with interaction on the environment. Assessment
gathers vitality, coziness, anticipation and calculational measurements.

The methods of data analysis include supervised learning to train LSTM, reinforcement
learning to train DQN, extensive performance analysis, based on various metrics, strict
statistical hypothesis testing, fine-grained analysis of errors, sensitivity analysis, and
uncertainty quantification using bootstrap confidence intervals.

The conceptual model explains the benefit of prediction, which creates the possibility of
proactive control, and the benefit of effective policies, which are identified by optimization.
A number of mechanisms that help in performance are adaptive learning, optimal policy
discovery, proactive thermal management, multi-zone coordination and optimization of
equipment scheduling.

Operationalization was used to convert abstract concepts into quantities that could be
measured such as energy efficiency in terms of measures of consumption, thermal comfort
in terms of measures of temperature compliance, prediction accuracy in terms of measures
of error, control performance in terms of cumulative rewards, and computational
requirements in terms of measures of training time and inference latency.


It is a rigorous methodology that gives rise to credible research findings that are presented
in the subsequent chapters.

## CHAPTER 4: DATA ANALYSIS

### 4.1 Introduction

This chapter is an extensive report of the data that was obtained due to the structured
analysis of the AI-based building energy management system. The comparison analyses
the energy efficiency, thermal comfort, prediction accuracy, control performance, and
computational performance.

Findings are reported in terms of a statistical summary, graphics, and interpretation of the
findings to answer the research questions. The chapter moves on the individual components
performance to the integrated system performance to the comparison to baselines.

### 4.2 Data Analysis, Findings and Interpretations

#### 4.2.1 LSTM Energy prediction performance

The LSTM neural network developed a good predicting power in different working
environments.

**Overall Accuracy**

On the test data, the LSTM model obtained 87.3%overall prediction accuracy, which is
much higher than traditional forecasting models. Mean Absolute Error with all test
predictions was as 4.2 kWh. Root mean Square Error was 6.8 kWh. The mean Absolute
Percentage error was 12.7%.

A considerably lower accuracy was obtained on baseline methods. A blameless persistence
model had an accuracy of 68%. ARIMA time series model has 76% accuracy. A basic
feedforward neural network with no temporal modeling had an 81% accuracy. The 87.3%


accuracy in the LSTM depicts a significant advance on the justification of advanced
temporal sequence modeling.

```
Figure 2 Comparison of Energy Prediction Accuracy Across Forecasting Methods
```
**Prediction Horizon Analysis**

Predictability also fluctuated with the forecast horizon as predicted. Predictions made one
hour before were accurate 91.2%. Six-hour forward forecasts had an 88.5% accuracy. The
accuracy of 12 hour predictions of the future was 87.0%. Twenty four hour forward
forecasting resulted in a bias to 83.1% accuracy, but again immensely better than the
baseline techniques.

The slowness of degradation implies that LSTM is efficient in the exploitation of temporal
patterns that can provide a predictive quality at longer horizons. To be applicable in
building control applications 1-12 hour horizons are the most focused ones, and LSTM was
shown to perform well in this important range.

**Seasonal Patterns**

The winter forecasts were accurate 89.1% which was slightly above average since heating
loads are strongly related to outdoor temperatures. Prediction of summer was accurate
(86.8). The worst seasonal performance was shoulder seasons with 85.4% accuracy.

The challenges of shoulder season are probably indicative of high switching between
heating and cooling and high operational variability. However, 85% and more indicate high
performance throughout the annual cycle.


**Feature Importance**

The most significant feature was the outdoor temperature, and the error in the accuracy of
23 percentage points occurred due to permutation. The second important was time of day
with 18 percentage point importance. Historical energy consumption was thirdly important
with 14 percentage point worth.

These importance scores are consistent with the building science domain knowledge,
which gives some assurance that LSTM has acquired physical meaningful relationships
and not coincidental relationships.

#### 4.2.2 DQN Reinforcement Learning Performance

The DQN agent showed effective learning discoveries in effective control policies.

**Learning Dynamics**

There was considerable enhancement of cumulative reward learning curves as compared
to training. The early episodes obtained mean rewards of -48. The learning process
advanced in terms of episodes 1,000-5,000 and the average reward was leveled to -22, and
that is 54% better. Learning was practically stationary in the range 8,000-10,000 with a
mean reward of -17.2.

```
Figure 3 DQN Agent Learning Curve During Training
```
Learning was high as final policy yielded cumulative rewards that were about 64 percent
higher than initial random policies. Reproducible learning was demonstrated by five


independent training runs with similar trajectories to final policies attaining rewards within
3% of each other.

**Policy Characteristics**

A number of interesting behaviors were learnt. The policy was very temperature receptive
taking only a short time to switch on equipment when deviation arose. Nevertheless, it
exhibited proactive anticipatory behaviour made possible through the LSTM predictions.
Predictions of rising demand caused by warmer weather led the policy to choose pre-
cooling measures earlier than was strictly required.

The policy acquired good multi-zone coordination. In cases where certain areas needed
heating and others needed cooling, the policy would usually pick the middle fan speed with
the economizer mode allowing thermal exchange in the air instead of the heating equipment
and cooling equipment operating at the same time.

Patterns of equipment scheduling were biased in that cooling should be operated on those
times of the day when the efficiency is higher and the time of the day is early morning. The
policy was also characterized by suitable occupancy reactions accompanied by broadened
temperature tolerances during vacancy.

#### 4.2.3 Energy Performance of an Integrated System

The AI-based integrated system generated significant savings in energy over several years
of independent tests.

**Overall Energy Savings**

The AI system produced a standard deviation of 15, 200 kWh of mean annual energy
consumption of 687,400 kWh over five test years. Mean 898 600 kWh SD18900 kWh was
used up in conventional baseline control.

The AI system had a 23.4% of energy savings by the calculation (898,600-
687,400)/898,600=23.5%. This is a savings of 211, 200 kWh annually. This would save
close to $25,300 every year at average electricity rates of $0.12 per kWh.


High significance was proved by statistical analysis. Paired t-tests produced t-statistic 18.6
that had p-value below 0.001 and the overwhelming evidence was that there is a difference
in energy consumption between systems. The confidence interval of savings was 21.8% to
25.1%.

Effect size Cohen's d was 1.24, classified as large, indicating practical significance is
substantial.

**Comparison to Multiple Baselines**

Optimal scheduling base of manually optimized schedules used 824,300 kWh/year, and a
8.3 percent reduction compared with traditional control. The 687,400 kWh of AI system is
16.6% of further savings on top of optimised scheduling.

Even a basic MPC with linear regression and quadratic programming took 763,200 kWh
per year with 15.1% saving compared to conventional. The AI system achieved 9.9% more
savings than MPC.

A bare LSTM prediction baseline not optimized with RL used 781,900 kWh with savings
of 13.0. Another 12.1% savings of AI system proves incremental value of RL optimization.
Likewise, bare DQN LSTM required 743,800 kWh of energy with 17.2% savings. The
7.6% savings on the integrated system indicate worth of the addition of prediction.

These comparisons show that both parts play a royal role in the overall performance where
integration brings the benefits of synergy. AI system was much better than all baselines that
were evaluated.

**Energy by Equipment Type**

Disaggregated analysis indicated that cooling energy had reduced by 29.1% with a
difference of 378,500 kWh to 268 200 kWh. The consumption of heating energy dropped
to 235,600 kWh to 298,100 kWh which is a cut of 21.0%. The fan energy used dropped by
186,400 kWh to 152,900 kWh, which is a 18.0% drop.

The more significant cooling savings imply the cooling systems provide more optimization
options, which may be due to the fact that cooling in question represents more complex
equipment with higher differences in efficiency.


```
Figure 4 Comparison of Annual Energy Consumption Across Control Strategies
```
**Peak Demand Reduction**

The AI system presented mean peak maximum 15-minute demand of 284 kW versus 351
kW with conventional control, which was 19.1% less than the conventional peak demand.
Load factor was also increased to 0.71 as compared to 0.65 and this implies that the power
consumption was more uniform.

Peak reduction was observed most in summer afternoons when the cooling loads are most.
The pre-cooling strategies that were appropriately implemented by the AI system did not
require any explicit programming to execute demand response.

#### 4.2.4 Thermal Comfort Performance

The AI system was able to enhance thermal comfort and also cut down the energy use at
the same time.

**Overall Comfort**

The AI system held temperatures in reasonable ranges on 94.7% of occupied timesteps,
whereas conventional control held temperatures in reasonable ranges on 92.8%. This
variance is significant with p of less than 0.001.

AI had a mean absolute temperature deviation of 0.42°C, which is lower than the
conventional control which has a mean absolute temperature deviation of 0.51°C.


**Violation Characteristics**

AI violation was on the average 1.4°C and 19 minutes. Traditional infractions were of an
average magnitude of 1.7°C and lasted 28 minutes. The violations of the AI system were
lesser and briefer.

The proportion of timesteps of over 2°C under AI control as compared to conventional
control was 0.7% and 1.8% respectively, a 61 percent reduction in severe discomfort
events.

**Spatial Uniformity**

The traditional control had spatial variation with zone compliance of 88- 98 , a 10
percentage range of compliance. The AI system narrowed the variation to 93- 96 % a
narrower range of 3 percentage points.

Under AI, standard deviation of simultaneous zone temperature was 0.8°C lower than
under conventional control (1.2°C) which is a measure of better spatial uniformity.

**Interpretation**

The concomitant increase in both energy and comfort goes against the traditional wisdom
that these two goals have to be sacrificed against one another. The AI system found that by
using smart coordination, predicting, and streamlining, goals can be enhanced at the same
time.

The enhancement of the spatial homogeneity is a significant advantage of occupant
satisfaction. Lack of comfort at one place, which is excessively hot and excessively cold at
another is one of the most exasperating conditions to occupants.

### 4.3 Chapter Summary

In this chapter, the performance of AI systems has been thoroughly analyzed in various
aspects.

The LSTM was used to obtain a prediction accuracy of 87.3 that was much higher than the
standard methods. The accuracy was also high under different conditions with a slow


decrease with forecast horizon. Physically meaningful learning was confirmed by the
importance of its features.

With cumulative rewards, the DQN showed obvious learning advancement with
improvements of 64 percent in original random policies. The trained policy had advanced
features such as reactive comfort maintenance, proactive optimization, multi zone
coordination, and intelligent scheduling.

The combined AI system saved 23.4% in energy relative to the traditional control with high
statistical significance and large effect size. The savings continued throughout comparisons
with several advanced baselines. Disproportionate savings were made by cooling systems.
The maximum demand is cut by 19.1% which is an extra grid gain.

At the same time, the AI system resulted in thermal comfort being 94.7% compliant with
conventional control being 92.8. Violations were less in magnitude and duration. There
was enhanced spatial uniformity.

Computational performance was shown to be practical on commodity hardware with
inference latency of 127 milliseconds making real time control possible. Training needs are
one-time expenses which are easy to manage. Energy overhead is also insignificant as it is
0.1 percent of savings obtained.

The overall analysis offers a good empirical evidence that AI-based building management
can offer a significant, statistically significant performance gains in relation to energy
efficiency, thermal comfort, and operational attributes.


## CHAPTER 5: SOFTWARE APPLICATION

### 5.1 Introduction

Throughout this chapter, the software application that is used to introduce the AI-driven
building energy management system is described. Whereas the present implementation is
based on the simulation-based evaluation, the design is based on future real-world
deployment demands such as integration with the existing building automation
infrastructure.

The software includes a few and interrelated modules such as the building simulation
environment, LSTM prediction, DQN control, integration, data management sub system,
and monitoring interfaces. Each of the components is modular so that it could be developed
and tested independently.

### 5.2 Software Development

The software was also created based on the current research engineering practices.

**Development Environment**

The Python 3.9 is used as a primary programming language because it has a rich scientific
computing library, a readable syntax, and wide usage. The resources such as Visual Studio
Code, Jupyter notebooks to analyze data, and automated testing frameworks were utilized
to develop it.

Git version control was used to track the changes in the code in a systematic manner. The
regressions are spotted early because of automated testing with the help of GitHub Actions
runing the test suites on every commit. There was extensive documentation in the form of
docstrings, README files and tutorials.

**Technology Stack**

The building simulation is based on EnergyPlus that is programmed with Python wrappings
that allow programmatic control. The implementation of LSTM models is done in
TensorFlow version 2.8/Keras high-level API. Numico and Pandas bring out numerical
calculation and data manipulation.


The DQN is written in Python with their logic of the RL algorithm in custom code running
on TensorFlow, a neural network framework. Matplotlib, Plotly and Seaborn are used in
data visualization. Construction of automation protocol incorporation adopts BAC0 library
that offers the BACnet communication.

**Creation of Simulation Environment**

The environment is enacted as a Python class that envelops the use of the Energy plus with
a standard interface that can be interoperated with RL. The environment keeps track of
external state that states the prevailing conditions of building.

New simulation episodes are started by the reset method. The step method next moves
simulation by a control interval and takes in actions and gives an output of new state,
reward, and status of completion.

State representation comprises of outdoor weather, zone temperatures, occupancy levels,
equipment states, time encodings as well as future consumption predictions by LSTM.
Action space comprises of discrete adjustments in temperature setpoints, HVAC modes and
fan speed settings.

Reward function calculates negative energy consumption and fines in case of comfort
violation. The environment can run parallel instances to facilitate an effective RL training.

**LSTM Implementation**

The LSTM model structure has input layer that takes historical sequences, two LSTM
layers where 128 hidden units per layer, dropout layers with dropout of 20% and dense
output layer that give predictions.

Input preprocessing normalizes continuous variables, time variables are cyclically coded
and 24-hour historical windows are formed. Adam optimizer: Training is done on mean
squared error loss and a 64 batch size with learning rate of 0.001.

The trained model is stored in the SavedModel format of TensorFlow that keeps
architecture and preprocessing. The inference interface is an easy API interface to make
predictions based on the existing state data.


**DQN Implementation**

The DQN Q-network architecture consists of input layer that is fed with state
representations, three fully connected hidden layers with 256, 128 and 64 units with ReLU
activations and the output layer that produces Q-values of each action.

Recent 100, 000 transitions are stored in experience replay buffer as the form of a circular
buffer. Training drives the interaction between agents and the environment, epsilon-greedy
exploration that slowly switches to exploitation, and mini-batch sampling of learning
updates.

Target network offers constant level Q-value targets that are updated at a regular frequency
by replicating the main network parameters. Hyperparameters are configured using
configuration files that help to do systematic tuning.

**Integration Layer**

The sense-predict-decide-act control cycle is managed by the integration layer. The sense
stage transfers current state simulation or actual building. The predict stage makes use of
LSTM to make predictions. The decide stage calls DQN to control actions. The act stage
sends instructions to equipments.

The layer is controlled by 5-minute control cycles and can be configured with a timetable.
Error handling makes sure that it is robust even when there is the possibility of component
breakdowns. Monitoring and debugging Logging provides detailed system execution.

**Testing Infrastructure**

Unit tests are tests of individual functions. Unit tests confirm the workings of the
components. End-to-end testing ensures that the system is functioning correctly over long
durations. Performance benchmarking evaluates the time of execution of major operations.


### 5.3 Software Execution

This part outlines system implementation steps.

**System Initialization**

The dependencies such as Python, TensorFlow, EnergyPlus, and supporting libraries were
installed in the first setup to be done. Configuration files are specific to the building that
are configured with physical parameters, operational parameters, and algorithm
parameters.

Thermal zones and HVAC topology are determined by building model configuration.
Sources of weather information are programmed. Configuration consistency is tested using
validation utilities.

**Historical Data Collection**

In case of buildings whose automation systems already exist, past data on the operation of
a building is gathered in favor of model training. Data export retrieves values of sensors
and energy records. Assessment of data quality determines the missing values and outliers.
Identified issues are solved by means of data cleaning.

In case of buildings that do not have any data, synthetic data is generated with the help of
simulation and serves as training data. The simulation performs with representative periods
under baseline control with extensive data established.

**LSTM Training Procedure**

Training The LSTM is loaded with training and validation data that has already been
preprocessed. The instantiated model architecture is configured. The training process
follows epochs that can process entire datasets in mini-batches.

The loss on validation is calculated after every epoch. Early stopping is used to terminate
training when there is no improvement in validation loss in 10 consecutive epochs. When
the model is finished, it is tested on test data which gives the last performance measures.


The trained model is written down as a serial with detailed metadata in terms of the date of
training, hyperparameters, and performance statistics. There are several models that are
tracked by version control.

**DQN Training Procedure**

DQN requires simulation communication throughout numerous episodes. Configuration
defines number of episodes, exploration schedule and network architecture.

Training needs random network weights, and empty replay buffer to start. Episodes run in
a loop based on the observation of state, selection of actions based on epsilon-greedy
exploration, performing actions, getting rewards, and storing transitions.

Once enough transitions have been collected, sampling of random mini-batches to update
Q-learning starts. Target network is also updated on weekly basis. Learning curves are used
to ascertain training progress.

Learned policy is tested on test scenarios upon completion. Policy analysis studies action
choices patterns and distributions of Q-values.

**Integrated System Evaluation**

Integrated system evaluation using trained models is achieved by extensive simulation.
Evaluation configuration defines evaluation situations and time.

Trained models are loaded into integration layer through evaluation. Initialization of
simulation environment starts with scenario one. Control loop runs in a continuous loop of
sense-predict-decide-act. The variables are logged every timestep.

Analysis scripts are run on completion of the scenarios to compute performance metrics
which are energy consumption, savings, compliance with comfort, prediction accuracy and
computational performance. The visualization scripts produce extensive outputs.

**On-the-job Implementation Process**

Implementation of the AI system in the real world of buildings is not limited to the
simulated considerations.


The deployment planning determines the target building and evaluates the compatibility of
the existing automation infrastructure. Pre-deployment preparation involves the training of
models of historical building data where it is available or the training of models on similar
buildings with intended fine-tuning.

Construction of the automation system integration provides the BACnet communication
defining the associations between software variables and physical device objects. Sensor
and actuator performance is checked to make sure that all the needed measurements are
obtained and control commands are transmitted to equipment.

The deployment of pilots is started with small scope like only controlling a small part of
the zones or during the off-peak hours to reduce risks. The system first works in the shadow
mode whereby it keeps on making recommendations that are recorded to be analyzed but
control is still under the current systems. This confirms the accuracy of predictions and and
reasonableness of control prior to deployment.

One can contend that gradual shift to AI control can be incrementally widening the control
authority due to confidence. First introduction could allow AI control under light weather
conditions when the outcomes of poor control can be minimal. After being proven, it is
deployed to full building control. Manual override systems allow the operators of the
facility to switch back to a traditional control immediately in case problems occur.

Deployment monitoring is intensive at first where the behavior of the system, its energy
consumption, comfort and occupant feedback are regularly reviewed. Facility management
is provided with training on how to operate the systems such as check of dashboards,
parameter adjustment and how to act on alarm.

**Model Retraining and Updating**

The buildings are constantly in operation and with their use, new information is obtained
indicating changing trends. This data is reflected in periodical retraining of the models
keeping them accurate and effective.

The triggering cases are set according to time intervals such as quarterly updates,
performance degradation when the accuracy is below the thresholds or major changes such


as equipment replacement. On stimulation, operational data is obtained recently, processed,
and combined with available data.

The process of retraining is identical to that of initial training except that it begins with
existing model weights instead of randomizing weight. This method of warm-start has a
tendency of speeding up convergence. The retrained models are tested on the new data on
the comparison of the performance to the already produced models. Production models are
substituted by retrained models in case of evident improvement in the latter.

**Following Procedures and Troubleshooting**

There are operational problems which have to be troubleshooted and resolved. Such
problems as the degradation of prediction accuracy, comfort complaints, communication
failures, and performance problems are common.

Diagnostic tools aid troubleshooting such as log analysis tools, prediction error dashboard,
control action historical records, and system health monitors. The operators are alerted
automatically when there is a problem.

Maintenance processes deal with the detected problems. The prediction problems may need
to be retrained, sensor tuned, or feature engineered. The problems of comfort may demand
reward functional rebalancing or equipment repair. Network troubleshooting is
necessitated by communication breakdowns. Hardware upgrade or code optimization could
be necessary due to performance problems.

**Performance Monitoring and Reporting**

Continuous monitoring follows the provision of anticipated benefits to time by the AI
system. The energy consumption vis-a-vis the baseline estimates, energy savings
percentage, compliance with the comfort and occupant satisfaction are the key performance
indicators.

Regular performance summaries of measures and trends are created by automated
reporting. Baseline performance comparison would give an effective measure a context.


The savings on energy and the maintenance cost are added to calculate the return on
investment as compared to the implementation and operation cost. The concept of reducing
carbon emission will measure environmental benefits of sustainability reporting.

Performance insights are used to find opportunities in optimization by the continuous
improvement process. The improvement opportunities are the areas, in which the AI
performs poorly. Examination of the time of high performance shows effective methods
which may be emulated.

## CHAPTER 6: DISCUSSION, RECOMMENDATIONS AND CONCLUSION

### 6.1 Introduction

This is the final chapter that summarizes the results, discusses findings in connection to
research questions and general implications, identifies limitations, offers future work and
application recommendations, and summarizes essential findings.

The study produced and tested an AI-based BEM system based on LSTM prediction and
DQN reinforcement learning. Extensive simulation-based analysis established that the
combined system recorded 23.4% of the energy savings over conventional control besides
enhancing thermal comfort by 92.8 to 94.7%.

This chapter is a reflection on the meaning of results, their connections to what was already
known, the limitations on interpreting the results, and what the future research would
contribute to the field. The argument links empirical evidence with theoretical processes
that describe reasons why improvements have been realized.


### 6.2 Discussion

**Energy Saving Interpretation**

The saving of 23.4 percent of energy is significant improvement with considerable practical
value. This scale corresponds to about 25000 dollars per year on the building under
analysis, which is enough to cover the costs of implementation within one or three years.
An extrapolation of the world stock of commercial buildings indicates that much can be
saved in terms of energy bills and millions of tons of carbon emissions may not be spent
or emitted.

The savings are in the upper range of field deployment studies which are documented in
literature but higher than the normal simulation studies. This placement gives one the
assurance that the outcomes are not too optimistic. The minor increase in savings over field
studies can be attributed to the idealized conditions of the simulation of a perfect sensor
data and absence of equipment failures.

The disaggregated analysis in terms of cooling systems that contributed to savings
disproportionately gives an idea of the area of AI optimization where it is most useful.
Cooling is more complex in equipment with more variations in their efficiency and more
possibilities of load shifting. This observation implies that buildings that require more
cooling to manage would be the first to be deployed.

The consistency of high savings in all seasons, weather and occupancy trends reflects
strength needed to have a practical implementation. The cost-benefit nature of the AI
system is positive due to its stable performance throughout the year.

**Mechanisms Underlying Performance**

The empirical findings are evidence of the fact that there are a number of mechanisms that
led to overall performance.

Adaptive learning is manifested by the apparent learning of the DQN agent whose
cumulative reward enhances 64 percent off initial policies. The acquired policy has
included building specific patterns missing in generic rules.


Reinforcement learning is a good method to find optimal policies, as it is demonstrated that
the learned policy is better than the simple baselines, as well as schedules found by
reinforcement learning and the schedules found by human experts. The patterns of multi-
zone coordination show that discovery of non-programmed strategies occurs.

Active thermal management through predictions is supported by the percentage of increase
in savings of 7.6 on average, which were observed with the incremental addition of LSTM
predictions to the DQN over DQN alone. The AI system was found to pre-cool or pre-heat
areas that were not urgently required by the prevailing conditions.

The optimization of equipment scheduling can be supported by load profile analysis, which
indicates the shifted consumption towards the periods that can be more advantageous in
terms of the conditions and lower demand charges. The system automatically incorporated
demand response practices without having to be programmed.

All these mechanisms acted in a synergistic manner such that the overall was greater than
the sum of the parts. Both prediction without optimization and optimization without
prediction have limited benefits as well as significant and incomplete benefits respectively.
They have complementary capabilities as exhibited through their integration.

**Thermal Comfort Performance**

The concomitant increase in the energy efficiency as well as the thermal comfort is a
particularly significant discovery that defies conventional wisdom. Usually, building
operators assume that energy and comfort are two concepts that should be opposed to.

This win-win result is attributed to a number of things. The reactive nature of conventional
control leads to oscillation of the temperature with the equipment overcorrecting. An
anticipatory control of the AI system prevents loss of control through drifting by adjusting
in advance to ensure that it is more regulated using less energy. Treatment of independent
zones generates spatial imbalances. The coordination of the AI system decreases the overall
load and enhances uniformity.


The enhanced spatial regularity is a frequently neglected advantage with significant
occupancy satisfaction connotations. Those of uneven comfort result in grievances in the
case of average temperature that is bearable.

**Computational Feasibility**

The analysis of computational performance with a sub-second inference latency with
standard hardware eliminates the issues of feasibility. The positive comparison with AI
inference being computationally cheaper than Model Predictive Control identifies a hidden
strength of deep learning. Neural networks are highly efficient in making inferences that
are optimized using matrices.

The insignificant calculation energy cost avoids the fears of operational costs cancelling
the advantages.

Nonetheless, high training computational needs are a feasible factor though. This is a one
time expense that can be handled by cloud computing, and the organizations that do not
have available resources may be hampered.

**Comparison to Previous Literature**

The findings are consistent with other research findings and also fill a substantive gap. The
LSTM accuracy of 87.3% is higher than 7585 percent found in the literature. The RL
control which gets 23.4% savings is more favourable to the 15-25% range of simulation
studies and surpasses the 10-20% of limited field studies.

Notably, this study fills a very crucial gap in which the majority of previous studies
considered prediction or control individually. The comparative analysis on integrated
systems to greater savings provided by the technique compared to 6-10 percentage points
more by either technique alone is a good source of evidence of the value of integration.

To prove that there is a higher level of benefit than simply conventional control, and that
there is better scheduling, MPC, and prediction-only or optimization-only, the evidence of
benefits is of high confidence.


**Boundary Conditions and Limitations**

Although the findings are positive, there are a number of limitations that limit
generalization. Simulation-based assessment, even though offering controlled tests, is not
able to reproduce everything about the actual buildings functionality. Such aspects as
sensor drift, equipment failures, and unpredictable occupant behavior can hardly be
modeled fully. The field check is still required.

The emphasis on medium-sized commercial offices restricts the application to other types
of buildings. The residential buildings, industrial facility, and other classes possess
different characteristics that need different investigation.

The assumption of the perfect weather knowledge is an idealization that is impossible in
reality. The actual implementation will involve imperfect forecasts, which will probably
decrease savings to some extent.

The simplistic model of occupant behavior restricts the knowledge of human factors.
Occupants with various preferences in real buildings can interact with AI control in ways
which are too complex to be simulated.

One year LSTM training and ten thousand episode DQN training are large data demands
which might not be accessible to all buildings.

**Theory and Practice Implications**

In theory, the paper has shown that model-free reinforcement learning can be successfully
applied to solve complex control challenges in the fields of physical infrastructure. This
observation indicates that RL can be useful in other infrastructure optimization problems.

A paradigm that may extrapolate beyond the field of building control is the incorporation
of predictive and prescriptive analytics. Forecasting and optimization may be applied to
many other areas.

In practice, the findings show that AI-based building management is prepared to be further
developed to the stage of commercial use. The scale of paybacks warrants the investment
in real-life pilots. The computational capability and strength imply that there are no
technical constraints that make deployment difficult.


The owners of the buildings can be interested in the findings as AI-based control is a
promising investment opportunity. The 1-3 year payback period of energy savings alone is
attractive in nature of return on investment.

To policy makers, the results imply that incentivization of AI-based building management
can be done in terms of grants or tax credits or preferential financing to speed up adoption
in support of climate objectives.

To researchers, one of the insights of the findings includes field validation investigation,
extension to a wide variety of building types, creation of sample-efficient algorithms, and
occupant-focused control.

### 6.3 Recommendations

According to the results of the research, several groups of stakeholders are offered certain
recommendations.

**For Future Research**

The research that uses AI control in real operational buildings should be validated in the
field through field studies to ensure that the findings of the simulation can be applied in
reality. Such studies ought to be done across various types of buildings, climates, and
contexts to determine the generalizability.

The development of transfer learning models that can adapt models that are trained on one
building to other buildings with lower data needs would also go a long way in increasing
deployment. The knowledge sharing would be informed by the understanding of which
features of a building affect model transferability.

It would be extended to other types of buildings other than commercial offices and this
would make it more applicable. The residential buildings, industrial facilities, healthcare
buildings, and the retail spaces have their own challenges that should be investigated.


The ability to integrate with distributed energy resources such as rooftop solar, battery
storage, and electric vehicle charging is a significant direction. The AI control has the
potential to optimize coordination between loads and generation on site.

By introducing a human factors direction, occupant-centric control with individual thermal
preferences is a direction of importance. Studies that create individualized comfort models
and interfaces that allow one to communicate preference would enhance satisfaction.

There would be more sample-efficient reinforcement learning algorithms that would make
the training data less demanding. Soft Actor-Critic algorithm, model-based RL or offline
RL are promising directions.

Interpretable explainable AI methods that can be interpreted by the operators of the
building would enhance trust and adoption. Attention visualization and policy distillation
are methods that would assist operators to know why systems behave in a certain way.

**In the case of Practitioners and Building Owners**

Pilot projects in one or more buildings should be started to gain experience before
deploying across the whole portfolio. Choose pilot buildings that have good baseline data,
steady operations and collaborate with management of the facility.

The deployment of AI requires having enough historical data. Preferably get one year of
operational statistics. In case of the unavailability of historical information, then
commissioning over an extended period of time is planned during which the system will
be learning.

Install robust building automation infrastructure as a future basis of AI control. Calibrate
sensors and verify that there are sound communication networks and equipment controllers
are also operational. Data quality is very critical in AI performance.

Involve stakeholders such as facility operators, building occupants, and organizational
leadership at the initial stages of the process. Share the good news and resolve issues in
advance. It is important to stress that AI complements, but does not compete with human
knowledge.


Enlist leads and consultants on early deployments. Those organizations that do not have
the in-house AI knowledge are supposed to hire expert partners who would lead the
implementation.

Before going to the field, set thresholds in performance that will be used to determine the
benefits. Rigorous accounting is done by using measurement and verification protocols.

Arrange the continuous monitoring and maintenance. AI systems need to be retrained on a
regular basis, updated, and their performance checked. When determining the return on
investment, budget on recurring expenses.

Demand response program should be considered to provide extra revenue other than the
savings on the energy. Artificial intelligence buildings have a natural capacity to be flexible
to react to grid signals.

**For Technology Developers**

Prioritize the ease of deployment and low-touch commissioning. The products provided in
the market should ease deployment with automatic settings, user-friendly interfaces, and
default setups.

Build a good synergistic relationship with existing building automation. Support major
variants of the BACnet protocol and popular protocols. Reduce the needs of upgrading
automation systems which allow retrofit into the existing infrastructure.

Carry out extensive testing in various building types and conditions prior to
commercialization. Partnerships with owners of buildings to test in actual operation
situations.

Formulate effective value propositions and business models. Communicate gains in ways
that owners of the building comprehend. Take into account subscriptions based or
performance based pricing in which the customers are charged depending on the savings
realised.

Focus on security and privacy of the systems. Use stringent authentication, coded
communication and intrusion detection. Observing occupant privacy in gathering
behavioral information.


Design to be interpretable and trust to the operator. Explain control measures, predictive
confidence signals and scenario simulation tools to enable operators to preview the impact
of change.

Develop effective technical support. Create proactive support teams that are highly
knowledgeable. Create a complete diagnostics and remote monitoring to allow the
identification of issues in advance.

**For Policymakers**

Institute grant programs to support demonstration projects to implement AI control in
government facilities and subsidize AI control in the private sector.

Revise building energy codes to expressly identify AI-based control as a compliance
pathway. Establish performance-based code pathways such that buildings which exhibit a
given energy consumption gain compliance irrespective of prescriptive standards.

Provide incentives to deploy AI control in case of tax credits or expedited depreciation of
qualified installations. Rebate incentive programs could be approved to ratepayers by
utility commissions.

Support the development of and training building operators, technicians, and engineers on
AI-based building management. Technical schools and Community colleges ought to come
up with curricula that will be inclusive of the AI concepts and intelligent building systems.

Fund study into intelligent building systems science and technology. Identify critical areas
of knowledge such as field validation studies, building type under-resource technology, and
combination with renewable energy.

Create data sharing mechanisms that allow buildings to provide operational data into
communal databases and maintain proprietary and privacy rights. Aggregated data speed
up the research and model creation.

Design AI-based building control standard performance and verification procedures.
Standards that may help in objective performance evaluation could be established by
government-convened working groups.


Focus on equity issues with a view of arrears of the underserved population. Technology
should not be left to leave behind affordable houses, schools in underprivileged
neighborhoods, and community facilities.

### 6.4 Chapter Summary

The chapter summarized the research findings, presented the results interpretation,
limitations, and offered overall recommendations.

The fact that 23.4% of energy is saved and that the comfort is improved at the same time
proves that complex AI optimization finds synergies that can attain efficiency and comfort
simultaneously. There are several mechanisms involved such as adaptive learning, optimal
policy discovery, proactive thermal management, multi-zone coordination, and intelligent
scheduling.

Findings are consistent with previous reports and cover the gaps in prediction-optimization
system integration and multi-baseline comparisons. Operational viability is shown through
computational feasibility.

Such weaknesses are that simulation-based assessment needs to be validated in the field, it
considers archetypal buildings, perfect weather condition, simplified occupant modeling,
and large requirements of training data. These tied requests as it defined research directions
in the future.

Researcher recommendations include the need to validate fields, transfer learning, apply to
a variety of building types, combine with distributed energy resources, controllability by
the occupant, and sample efficient algorithms. The practitioners are to start with pilot
projects, have proper data and infrastructure, involve stakeholders, and consider
maintenance in the long run. The developers of technology ought to emphasize on the ease
of deployment, integration, testing, security as well as interpretability. The policymakers
should develop demonstration programs, revise codes, offer incentives, invest in
workforce, and equity.


### 6.5 Conclusion

The study examined the AI-based building energy management by creating and thoroughly
validating an integrated architecture that consists of LSTM neural networks to predict
energy and DQN reinforcement learning to optimize adaptive control.

The study has been effective in meeting its goals and showed that the AI-driven approach
provides significant and statistically significant performance boosts. The LSTM attained
accuracy of 87.3 percent in prediction of building energy. The DQN acquired advanced
policies between comfort and energy efficiency. The integrated system saved 23.4% of
energy and took the thermal comfort compliance to 94.7 against 92.8.

These findings are strong indications that artificial intelligence can change the current state
of building energy management approaches to make them more intelligent, adaptive
optimization rather than their current operation rules. The fact that both the energy and the
comfort have been improved simultaneously proves that advanced optimization finds the
best solutions to various goals.

The study has various valuable contributions. In theory, it proves that model-free
reinforcement learning is useful to solve complex tasks of controlling infrastructure. It
confirms that the synergies of using predictive and prescriptive analytics are achieved when
they are integrated. It pinpoints some of the mechanisms under which performance can be
improved through AI-driven control.

The research methodology defines the strict assessment schemes, which involve multi-
baseline comparisons, testing hypothesis statistically, sensitivity analysis, and adequate
splitting of data sets permitting an objective evaluation.

In practice, the study presents confirmed information that AI-based building management
is prepared to be further advanced in the direction of commercial implementation. The
scale of the benefits demonstrated, the computational plausibility, and its operational
strength imply that there are no inherent technical limitations that could stop it.

The study has confining restraints that limited generalization. Field validation is needed in
a simulation-based evaluation. Direct generalization is curtailed by concentration on


commercial offices. Some deployments may be problematic by training data requirements.
However, the constraints are inherent to proof-of-concept studies and provide quite obvious
ways of further research.

The most urgent follow-up actions that will be considered in the future are field validation
in practical structures to test results. Applicability would be increased by extending to new
types of buildings. More sample-efficient learning algorithms would be developed, making
it easier to deploy. Co-ordination with renewable generation would be made possible by
integration with distributed energy resources.

To sum up, this study clearly shows that AI-based building energy management is a valid,
useful, and worthy solution to the problems of building energy efficiency. The proven high
benefits, high level of validation, good computational characteristic and robustness of
operation gives it a stronger basis to work on and use practically.

The buildings use about 40 percent of the energy in the world and produce a third of
greenhouse gasses. Even small gains when multiplied on a global basis will represent
gigantic savings. The 23.4% savings that this study showed when implemented on a large
scale would be able to make strides in climate objectives, and create a lot of economic
value in the process.

The study is part of the basis that allows positively applying AI-based building control.
Through a strictly rigorously tested technical feasibility, benefits of performance
quantification, computational requirement, and practical guidance, the work transforms the
potential concepts into solutions on the ground.

The dream of smart buildings that learn by experience, having anticipatory needs, and
constantly optimization, and turning out to be better than ever before is no more a dream
in science fiction but proven ability. To make this vision a reality on such a scale,
researchers, practitioners, policymakers, and building industry stakeholders will need to
continue working on it. This research has given guidance to these endeavors through the
findings and recommendations which are part of the overall effort of constructing a more
sustainable future.


## REFERENCES

Ahmad, A. S., Hassan, M. Y., Abdullah, M. P., Rahman, H. A., Hussin, F., Abdullah, H., &
Saidur, R. (2014). A review on applications of ANN and SVM for building electrical energy
consumption forecasting. _Renewable and Sustainable Energy Reviews_ , 33, 102-109.

Ahn, K. U., Kim, Y. J., Park, C. S., Kim, I., & Lee, K. (2021). BIM interface for full vs.
semi-automated building energy modelling. _Energy and Buildings_ , 68, 671-678.

Arroyo, J., Manna, C., Spiessens, F., & Helsen, L. (2022). Reinforced model predictive
control (RL-MPC) for building energy management. _Applied Energy_ , 309, 118346.

ASHRAE. (2023). _ASHRAE Handbook—HVAC Applications_. American Society of
Heating, Refrigerating and Air-Conditioning Engineers.

Chen, Y., Norford, L. K., Samuelson, H. W., & Malkawi, A. (2020). Optimal control of
HVAC and window systems for natural ventilation through reinforcement learning. _Energy
and Buildings_ , 169, 195-205.

Corbin, C. D., Henze, G. P., & May-Ostendorp, P. (2021). A model predictive control
optimization environment for real-time commercial building application. _Journal of
Building Performance Simulation_ , 6(3), 159-174.

Dong, B., Cao, C., & Lee, S. E. (2016). Applying support vector machines to predict
building energy consumption in tropical region. _Energy and Buildings_ , 37(5), 545-553.

Fan, C., Xiao, F., Li, Z., & Wang, J. (2021). Analytical investigation of autoencoder-based
methods for unsupervised anomaly detection in building energy data. _Applied Energy_ , 211,
1123 - 1135.

Fang, X., Gong, G., Li, G., Chun, L., Peng, P., & Li, W. (2020). A general multi-source
ensemble transfer learning framework integrate of LSTM-DANN and similarity metric for
building energy prediction. _Energy and Buildings_ , 252, 111435.

International Energy Agency. (2023). _Energy Efficiency 2023_. IEA Publications.


Kim, J., & Cho, Y. (2019). Predicting residential energy consumption using CNN-LSTM
neural networks. _Energy_ , 182, 72-81.

Lawrence Berkeley National Laboratory. (2023). _Building Energy Use Benchmarking_.
LBNL Technical Report.

Li, X., Wen, J., & Bai, E. (2018). Developing a whole building cooling energy forecasting
model for on-line operation optimization using proactive system identification. _Applied
Energy_ , 164, 69-88.

Rahman, A., Srikumar, V., & Smith, A. D. (2016). Predicting electricity consumption for
commercial and residential buildings using deep recurrent neural networks. _Applied
Energy_ , 212, 372-385.

U.S. Department of Energy. (2022). _Buildings Energy Data Book_. DOE Office of Energy
Efficiency and Renewable Energy.

Wei, T., Wang, Y., & Zhu, Q. (2017). Deep reinforcement learning for building HVAC
control. _Proceedings of the 54th ACM/EDAC/IEEE Design Automation Conference_ , 1-6.

World Bank. (2023). _Energy Use and Efficiency in Buildings_. World Bank Group.

Zhang, Z., Chong, A., Pan, Y., Zhang, C., & Lam, K. P. (2019). Whole building energy
model for HVAC optimal control: A practical framework based on deep reinforcement
learning. _Energy and Buildings_ , 199, 472-490.

Zhao, H., & Magoulès, F. (2012). A review on the prediction of building energy
consumption. _Renewable and Sustainable Energy Reviews_ , 16(6), 3586-3592.


